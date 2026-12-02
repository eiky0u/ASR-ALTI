import torch
from torch.nn.utils.rnn import pad_sequence

from src.datasets.librispeech import BOS_ID, EOS_ID, PAD_ID


def collate_fn(items):
    waveforms = [item["waveform"] for item in items]
    tokens = [item["tokens"] for item in items]
    decoder_inputs = [torch.cat((seq.new_tensor([BOS_ID]), seq)) for seq in tokens]
    decoder_targets = [torch.cat((seq, seq.new_tensor([EOS_ID]))) for seq in tokens]
    return {
        "utterance_ids": [item["utterance_id"] for item in items],
        "texts": [item["text"] for item in items],
        "waveforms": pad_sequence(waveforms, batch_first=True),
        "waveform_lengths": torch.tensor([len(wav) for wav in waveforms]),
        "tokens": pad_sequence(tokens, batch_first=True, padding_value=PAD_ID),
        "token_lengths": torch.tensor([len(seq) for seq in tokens]),
        "decoder_inputs": pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_ID),
        "decoder_targets": pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_ID),
    }
