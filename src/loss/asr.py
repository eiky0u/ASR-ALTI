import math

from torch import nn
from torch.nn import functional as F

from src.datasets.librispeech import BLANK_ID, PAD_ID


class ASRLoss(nn.Module):
    def __init__(self, ctc_weight=0.3, label_smoothing=0.0):
        super().__init__()
        if not 0 <= ctc_weight <= 1 or not 0 <= label_smoothing < 1:
            raise ValueError("Invalid CTC weight or label smoothing")
        self.ctc_weight = ctc_weight
        self.label_smoothing = label_smoothing

    def forward(
        self, ctc_logits, decoder_logits, encoder_lengths, tokens,
        token_lengths, decoder_targets, **kwargs,
    ):
        batch_size = tokens.size(0)
        ctc_loss = F.ctc_loss(
            ctc_logits.float().log_softmax(-1).transpose(0, 1),
            tokens,
            encoder_lengths,
            token_lengths,
            blank=BLANK_ID,
            reduction="sum",
            zero_infinity=True,
        ) / batch_size

        log_probs = decoder_logits.float().log_softmax(-1)
        selected = log_probs.gather(-1, decoder_targets.unsqueeze(-1)).squeeze(-1)
        token_loss = -selected
        if self.label_smoothing:
            # KL from a target distribution that spreads smoothing mass over incorrect classes.
            smooth = self.label_smoothing / (log_probs.size(-1) - 1)
            confidence = 1 - self.label_smoothing
            entropy_term = confidence * math.log(confidence) + self.label_smoothing * math.log(smooth)
            token_loss = -confidence * selected - smooth * (log_probs.sum(-1) - selected) + entropy_term
        seq_loss = token_loss.masked_fill(decoder_targets.eq(PAD_ID), 0).sum() / batch_size
        return {
            "loss": self.ctc_weight * ctc_loss + (1 - self.ctc_weight) * seq_loss,
            "ctc_loss": ctc_loss,
            "seq_loss": seq_loss,
        }
