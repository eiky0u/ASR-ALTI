"""Encoder rollout adapted from mt-upc/transformer-contributions-nmt (Apache-2.0)."""

import torch


def rollouts(attention, convolution=None):
    """Return per-layer full, attention-only, convolution-only and path masses."""
    layers, frames, width = attention.shape
    if not layers or not frames or frames != width:
        raise ValueError("Expected a nonempty [layers, frames, frames] tensor")
    identity = torch.eye(frames, device=attention.device, dtype=attention.dtype)
    if convolution is None:
        convolution = identity.expand_as(attention)
    if convolution.shape != attention.shape:
        raise ValueError("Mismatched attention and convolution shapes")

    histories = {}
    full = attn = conv = identity
    stationary = identity
    only_a = only_c = mixed = torch.zeros_like(identity)
    for a, c in zip(attention, convolution):
        full = c @ (a @ full)
        attn = a @ attn
        conv = c @ conv
        # Update disjoint path classes without subtracting nearly equal products.
        for matrix, kind in ((a, "attention"), (c, "convolution")):
            diag = matrix.diag()[:, None]
            off = matrix - matrix.diag().diag()
            if kind == "attention":
                mixed = matrix @ mixed + off @ only_c
                only_a = matrix @ only_a + off @ stationary
                only_c = diag * only_c
            else:
                mixed = matrix @ mixed + off @ only_a
                only_c = matrix @ only_c + off @ stationary
                only_a = diag * only_a
            stationary = diag * stationary
        torch.testing.assert_close(stationary + only_a + only_c + mixed, full)
        torch.testing.assert_close(full.sum(-1), torch.ones_like(full[:, 0]))
        for key, value in zip(
            ("full", "attention_only", "convolution_only", "stationary",
             "attention_paths", "convolution_paths", "mixed_paths"),
            (full, attn, conv, stationary, only_a, only_c, mixed),
        ):
            histories.setdefault(key, []).append(value)
    return {key: torch.stack(values) for key, values in histories.items()}
