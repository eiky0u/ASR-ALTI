import math
from collections import defaultdict
from heapq import nlargest
from itertools import groupby

import torch
from torch.nn.utils.rnn import pad_sequence

from src.datasets.librispeech import BLANK_ID, BOS_ID, EOS_ID, PAD_ID, load_tokenizer

SPECIAL_TOKENS = {BLANK_ID, BOS_ID, EOS_ID}
NEG_INF = -math.inf


class CTCDecoder:
    def __init__(self, tokenizer_path, vocab_size):
        self.tokenizer = load_tokenizer(tokenizer_path, vocab_size)

    def __call__(self, ctc_logits, encoder_lengths, **kwargs):
        best_paths = ctc_logits.argmax(dim=-1).tolist()
        hypotheses = [
            [token for token, _ in groupby(path[:length]) if token not in SPECIAL_TOKENS]
            for path, length in zip(best_paths, encoder_lengths.tolist())
        ]
        return self.tokenizer.decode(hypotheses)


def log_add(first, second):
    high = max(first, second)
    if high == NEG_INF:
        return high
    return high + math.log1p(math.exp(min(first, second) - high))


def prefix_beam_search(log_probs, beam_size, frame_topk):
    """Track probability mass for each prefix ending in a blank or a token."""
    candidates = log_probs.clone()
    candidates[:, list(SPECIAL_TOKENS)] = NEG_INF
    values, indices = candidates.topk(min(frame_topk, candidates.size(-1) - len(SPECIAL_TOKENS)))
    blanks = log_probs[:, BLANK_ID].tolist()
    beams = [((), (0.0, NEG_INF))]

    for t, (blank, scores, tokens) in enumerate(zip(blanks, values.tolist(), indices.tolist())):
        next_beams = defaultdict(lambda: [NEG_INF, NEG_INF])
        frame = dict(zip(tokens, scores))
        missing = sorted({prefix[-1] for prefix, _ in beams if prefix and prefix[-1] not in frame})
        recurrent_scores = dict(zip(missing, log_probs[t, missing].tolist()))
        for prefix, (blank_end, token_end) in beams:
            total = log_add(blank_end, token_end)
            same = next_beams[prefix]
            same[0] = log_add(same[0], total + blank)
            last = prefix[-1] if prefix else None
            if last is not None:
                score = frame[last] if last in frame else recurrent_scores[last]
                same[1] = log_add(same[1], token_end + score)
            for token, score in frame.items():
                extended = next_beams[prefix + (token,)]
                base = blank_end if token == last else total
                extended[1] = log_add(extended[1], base + score)
        viable = ((prefix, scores) for prefix, scores in next_beams.items()
                  if max(scores) > NEG_INF)
        beams = nlargest(beam_size, viable, key=lambda item: log_add(*item[1]))
    return [(prefix, log_add(*scores)) for prefix, scores in beams]


class JointDecoder:
    """Rescore a CTC prefix beam with the autoregressive decoder."""

    def __init__(self, model, tokenizer_path, vocab_size, beam_size=10, ctc_weight=0.4, frame_topk=20):
        if beam_size < 1 or frame_topk < 1 or not 0 <= ctc_weight <= 1:
            raise ValueError("Invalid beam size, frame shortlist size, or CTC weight")
        self.model = model
        self.tokenizer = load_tokenizer(tokenizer_path, vocab_size)
        self.beam_size = beam_size
        self.ctc_weight = ctc_weight
        self.frame_topk = frame_topk

    def __call__(self, ctc_logits, encoder_states, encoder_lengths, **kwargs):
        log_probs = ctc_logits.float().log_softmax(dim=-1).cpu()
        predictions = []
        for index, length in enumerate(encoder_lengths.tolist()):
            beam = prefix_beam_search(log_probs[index, :length], self.beam_size, self.frame_topk)
            predictions.append(self.rescore(beam, encoder_states[index, :length]))
        return self.tokenizer.decode(predictions)

    def rescore(self, beam, states):
        device = states.device
        inputs = [torch.tensor((BOS_ID, *prefix), device=device) for prefix, _ in beam]
        targets = [torch.tensor((*prefix, EOS_ID), device=device) for prefix, _ in beam]
        inputs = pad_sequence(inputs, batch_first=True, padding_value=PAD_ID)
        targets = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
        lengths = inputs.new_full((len(beam),), states.size(0))
        logits = self.model.decode(inputs, states.unsqueeze(0).expand(len(beam), -1, -1), lengths)
        log_probs = logits.float().log_softmax(dim=-1)
        selected = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        attention = selected.masked_fill(targets.eq(PAD_ID), 0).sum(1)
        ctc = attention.new_tensor([score for _, score in beam])
        scores = (1 - self.ctc_weight) * attention + self.ctc_weight * ctc
        scores = scores / targets.ne(PAD_ID).sum(1)
        return list(beam[scores.argmax().item()][0])
