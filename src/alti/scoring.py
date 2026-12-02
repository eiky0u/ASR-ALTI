"""ALTI+ L1 contributions, adapted from the upstream fairseq wrapper."""

import torch
from torch.nn import functional as F


def score(vectors, actual, bias, targets):
    """Rows are target frames. Check against the observed residual output."""
    reconstruction = vectors.sum(1) + bias
    torch.testing.assert_close(reconstruction, actual, atol=3e-5, rtol=1e-4)
    distance = (vectors - actual[:, None]).abs().sum(-1)
    weights = (actual.abs().sum(-1, keepdim=True) - distance).clamp_min(0)
    total = weights.sum(-1, keepdim=True)
    empty = total.squeeze(-1) == 0
    weights = weights / torch.where(empty[:, None], 1, total)
    weights[empty, targets[empty]] = 1
    return weights, int(empty.sum()), (reconstruction - actual).abs().max().item()


def attention_scores(residual, values, probabilities, projection, observed, value_bias=None):
    """Actual per-head values [H,T,Dh] and probabilities [H,T,T]."""
    heads, frames, head_dim = values.shape
    output_weights = projection.weight.reshape(-1, heads, head_dim)
    projected = torch.einsum("hjd,ohd->hjo", values, output_weights)
    bias = projection.bias if projection.bias is not None else 0
    if value_bias is not None:
        bias = bias + F.linear(value_bias, projection.weight)
    rows = []
    empty = 0
    error = 0
    for targets in torch.arange(frames, device=residual.device).split(16):
        vectors = torch.einsum("htj,hjo->tjo", probabilities[:, targets], projected)
        vectors[torch.arange(len(targets)), targets] += residual[targets]
        matrix, count, deviation = score(vectors, observed[targets], bias, targets)
        rows.append(matrix)
        empty += count
        error = max(error, deviation)
    return torch.cat(rows), empty, error
