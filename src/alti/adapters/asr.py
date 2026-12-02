from contextlib import ExitStack

import torch
from torch.nn import functional as F

from src.alti.scoring import attention_scores, score
from src.model.encoder import ConformerBlock


def convolution_scores(module, inputs, padding, observed):
    """Attribute a depthwise convolution branch using observed normalization and SiLU gates."""
    gated = module.local_inputs(inputs, padding)[0]
    depthwise = module.depthwise
    convolved = depthwise(gated.T.unsqueeze(0))[0].T
    norm = module.output_norm
    activation_input = norm(convolved)
    gate = activation_input.sigmoid()
    scale = norm.weight * torch.rsqrt(
        convolved.var(-1, unbiased=False, keepdim=True) + norm.eps
    )
    kernel = depthwise.weight[:, 0].T
    device = gated.device
    frames, channels = gated.shape
    offsets = torch.arange(len(kernel), device=device) - depthwise.padding[0]
    conv_bias = depthwise.bias
    projected_bias = F.linear(
        ((conv_bias - conv_bias.mean()) * scale + norm.bias) * gate,
        module.output_projection.weight,
        module.output_projection.bias,
    )
    rows = []
    zero_rows = 0
    max_error = 0.0
    for targets in torch.arange(frames, device=device).split(16):
        sources = targets[:, None] + offsets
        valid = (sources >= 0) & (sources < frames)
        local = gated[sources.clamp(0, frames - 1)] * kernel
        local = (local - local.mean(-1, keepdim=True)) * (scale[targets] * gate[targets])[:, None]
        vectors = gated.new_zeros(len(targets), frames, channels)
        row, tap = valid.nonzero(as_tuple=True)
        vectors[row, sources[row, tap]] = F.linear(local[row, tap], module.output_projection.weight)
        vectors[torch.arange(len(targets), device=device), targets] += inputs[0, targets]
        result, empty, error = score(vectors, observed[0, targets], projected_bias[targets], targets)
        rows.append(result)
        zero_rows += empty
        max_error = max(max_error, error)
    return torch.cat(rows), zero_rows, max_error


@torch.inference_mode()
def analyze_encoder(model, audio):
    model.eval()
    matrices = {"attention": [], "convolution": []}
    diagnostics = []
    captured = {}

    def record(module, result):
        matrix, zero_rows, max_error = result
        matrices[module].append(matrix)
        diagnostics.append({
            "module": module,
            "layer": len(matrices[module]),
            "zero_rows": zero_rows,
            "max_abs_error": max_error,
        })

    def capture_residual(module, inputs):
        captured["residual"] = inputs[0][0]

    def attention_hook(module, inputs, output):
        residual = captured["residual"]
        query, key, values, mask = module.projected_inputs(*inputs)
        attention = query @ key.transpose(-1, -2) * module.head_dim ** -0.5
        if mask.dtype == torch.bool:
            attention = attention.masked_fill(~mask, -torch.inf)
        else:
            attention = attention + mask
        bias = module.qkv.bias.chunk(3)[2]
        centered = values[0] - bias.view(module.heads, 1, module.head_dim)
        record(
            "attention",
            attention_scores(
                residual, centered, attention[0].softmax(-1), module.output,
                residual + output[0], bias,
            ),
        )

    def conv_hook(module, args, output):
        features, padding = args
        record("convolution", convolution_scores(module, features, padding, features + output))

    with ExitStack() as stack:
        for block in model.encoder:
            stack.callback(block.attention_norm.register_forward_pre_hook(capture_residual).remove)
            stack.callback(block.attention.register_forward_hook(attention_hook).remove)
            if isinstance(block, ConformerBlock):
                stack.callback(block.convolution.register_forward_hook(conv_hook).remove)
        model.encode(audio.unsqueeze(0), audio.new_tensor([len(audio)], dtype=torch.long))
    return {key: torch.stack(value) for key, value in matrices.items() if value}, diagnostics
