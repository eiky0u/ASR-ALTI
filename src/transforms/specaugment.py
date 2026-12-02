import torch
from torch import nn
from torch.nn import functional as F

from src.transforms.features import padding_mask


class SpecAugment(nn.Module):
    def __init__(self, time_masks, time_width, frequency_masks, frequency_width, warp_window):
        super().__init__()
        self.time_masks = time_masks
        self.time_width = time_width
        self.frequency_masks = frequency_masks
        self.frequency_width = frequency_width
        self.warp_window = warp_window

    @staticmethod
    def mask_intervals(lengths, axis_size, count, width):
        shape = (lengths.size(0), count)
        widths = torch.randint(width[0], width[1], shape, device=lengths.device)
        widths = widths.minimum(lengths[:, None])
        starts = (torch.rand(shape, device=lengths.device) * (lengths[:, None] - widths + 1)).long()
        positions = torch.arange(axis_size, device=lengths.device)
        return ((positions >= starts[..., None]) & (positions < (starts + widths)[..., None])).any(1)

    def forward(self, features, lengths):
        batch, time, bands = features.shape
        time_mask = self.mask_intervals(lengths, time, self.time_masks, self.time_width)
        frequency_mask = self.mask_intervals(
            torch.full_like(lengths, bands), bands, self.frequency_masks, self.frequency_width
        )
        padding = padding_mask(lengths, time)
        mean = features.sum((1, 2)) / (lengths * bands)
        masked = features.masked_fill(padding.unsqueeze(-1), 0)
        masked = torch.where(time_mask[:, :, None] | frequency_mask[:, None, :],
                             mean[:, None, None], masked)
        masked = masked.masked_fill(padding.unsqueeze(-1), 0)
        if not self.warp_window or time <= 2 * self.warp_window + 1:
            return masked

        # Map a displaced control point back to its original frame. Each side
        # of the utterance stretches independently and keeps its endpoint fixed.
        end = (lengths - 1).float()
        window = self.warp_window
        center = window + (torch.rand(batch, device=features.device) * (end - 2 * window).clamp_min(0)).floor()
        shift = torch.randint(-window, window + 1, (batch,), device=features.device)
        target = (center + shift).clamp_min(1).minimum((end - 1).clamp_min(1))
        frames = torch.arange(time, device=features.device, dtype=features.dtype)[None, :]
        left = frames * (center / target)[:, None]
        right = center[:, None] + (frames - target[:, None]) * (
            (end - center) / (end - target).clamp_min(1)
        )[:, None]
        source = torch.where(frames <= target[:, None], left, right)
        source = torch.where((end > 2 * window)[:, None], source, frames)
        freq = torch.linspace(-1, 1, bands, device=features.device)
        grid = torch.stack(
            (freq.expand(batch, time, bands), (2 * source / (time - 1) - 1)[:, :, None].expand(-1, -1, bands)),
            dim=-1,
        )
        warped = F.grid_sample(masked[:, None], grid, mode="bicubic", align_corners=True)
        return warped[:, 0].masked_fill(padding.unsqueeze(-1), 0)
