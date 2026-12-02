import torch
from torch import nn
from torchaudio.transforms import MelSpectrogram

from src.datasets.librispeech import SAMPLE_RATE


def padding_mask(lengths, width):
    return torch.arange(width, device=lengths.device)[None, :] >= lengths[:, None]


class LogMelFeatures(nn.Module):
    def __init__(self, n_mels=80, n_fft=400, hop_length=160):
        super().__init__()
        self.hop_length = hop_length
        self.mels = MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
            pad_mode="constant",
            window_fn=torch.hamming_window,
        )

    def forward(self, waveforms, waveform_lengths):
        features = self.mels(waveforms).transpose(1, 2).clamp_min(1e-10)
        features = 10 * features.log10()
        lengths = waveform_lengths // self.hop_length + 1
        padding = padding_mask(lengths, features.size(1)).unsqueeze(-1)
        peak = features.masked_fill(padding, -torch.inf).amax(dim=(1, 2), keepdim=True)
        return features.maximum(peak - 80), lengths


class GlobalNormalization(nn.Module):
    """Track the running average of the utterance means and standard deviations."""

    def __init__(self, n_mels, update_until_epoch):
        super().__init__()
        self.update_until_epoch = update_until_epoch
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("std", torch.ones(n_mels))
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, features, padding, lengths):
        lengths = lengths.unsqueeze(-1)
        valid = ~padding.unsqueeze(-1)
        means = (features * valid).sum(1) / lengths
        centered = (features - means[:, None]) * valid
        stds = (centered.square().sum(1) / (lengths - 1).clamp_min(1)).sqrt()
        self.batches.add_(1)
        weight = self.batches.float().reciprocal()
        self.mean.lerp_(means.mean(0), weight)
        self.std.lerp_(stds.clamp_min(1e-10).mean(0), weight)

    def forward(self, features, lengths, epoch):
        padding = padding_mask(lengths, features.size(1))
        if self.training and epoch < self.update_until_epoch:
            self.update(features, padding, lengths)
        normalized = (features - self.mean) / self.std.clamp_min(1e-5)
        return normalized.masked_fill(padding.unsqueeze(-1), 0)
