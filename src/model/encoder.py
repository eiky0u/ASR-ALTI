import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalPosition(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        rates = torch.exp(-math.log(10000) * torch.arange(0, d_model, 2) / d_model)
        self.register_buffer("rates", rates, persistent=False)
        self.d_model = d_model

    def forward(self, positions):
        phase = positions[:, None] * self.rates
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :self.d_model]


class SelfAttention(nn.Module):
    def __init__(self, d_model, heads, dropout, relative=False):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by the number of attention heads")
        self.heads = heads
        self.head_dim = d_model // heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.relative = relative
        if relative:
            self.position = SinusoidalPosition(d_model)
            self.position_projection = nn.Linear(d_model, d_model, bias=False)
            self.content_bias = nn.Parameter(torch.zeros(heads, self.head_dim))
            self.position_bias = nn.Parameter(torch.zeros(heads, self.head_dim))

    def projected_inputs(self, inputs, padding):
        batch, time, _ = inputs.shape
        qkv = self.qkv(inputs).reshape(batch, time, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention_mask = ~padding[:, None, None, :]

        if self.relative:
            steps = torch.arange(time, device=inputs.device)
            offsets = steps[None, :] - steps[:, None] + time - 1
            positions = self.position(
                torch.arange(1 - time, time, device=inputs.device)
            )
            keys = self.position_projection(positions.to(inputs.dtype))
            keys = keys.reshape(2 * time - 1, self.heads, self.head_dim).transpose(0, 1)
            position_query = query + self.position_bias.to(query.dtype)[None, :, None, :]
            relative_scores = position_query @ keys.transpose(-1, -2)
            attention_mask = relative_scores.gather(
                -1, offsets.expand(batch, self.heads, -1, -1)
            ) * self.head_dim ** -0.5
            attention_mask = attention_mask.masked_fill(padding[:, None, None, :], -torch.inf)
            query = query + self.content_bias.to(query.dtype)[None, :, None, :]
        return query, key, value, attention_mask

    def forward(self, inputs, padding):
        query, key, value, mask = self.projected_inputs(inputs, padding)
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.output(result.transpose(1, 2).flatten(2))


def feed_forward(d_model, d_ffn, dropout, activation):
    return nn.Sequential(
        nn.Linear(d_model, d_ffn), activation(), nn.Dropout(dropout), nn.Linear(d_ffn, d_model)
    )


class TransformerBlock(nn.Module):
    def __init__(self, d_model, heads, d_ffn, dropout):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = SelfAttention(d_model, heads, dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = feed_forward(d_model, d_ffn, dropout, nn.GELU)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, padding):
        features = inputs + self.dropout(self.attention(self.attention_norm(inputs), padding))
        return features + self.dropout(self.ffn(self.ffn_norm(features)))


class ConformerConv(nn.Module):
    def __init__(self, d_model, kernel_size, dropout):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("Conformer convolution requires an odd kernel size")
        self.input_norm = nn.LayerNorm(d_model)
        self.input_projection = nn.Linear(d_model, 2 * d_model)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def local_inputs(self, inputs, padding):
        gated = F.glu(self.input_projection(self.input_norm(inputs)), dim=-1)
        return gated.masked_fill(padding.unsqueeze(-1), 0)

    def forward(self, inputs, padding):
        gated = self.local_inputs(inputs, padding)
        convolved = self.depthwise(gated.transpose(1, 2)).transpose(1, 2)
        return self.dropout(self.output_projection(F.silu(self.output_norm(convolved))))


class ConformerBlock(nn.Module):
    def __init__(self, d_model, heads, d_ffn, dropout, kernel_size):
        super().__init__()
        self.first_norm = nn.LayerNorm(d_model)
        self.first_ffn = feed_forward(d_model, d_ffn, dropout, nn.SiLU)
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = SelfAttention(d_model, heads, dropout, relative=True)
        self.convolution = ConformerConv(d_model, kernel_size, dropout)
        self.last_norm = nn.LayerNorm(d_model)
        self.last_ffn = feed_forward(d_model, d_ffn, dropout, nn.SiLU)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, padding):
        features = inputs + 0.5 * self.dropout(self.first_ffn(self.first_norm(inputs)))
        features = features + self.dropout(self.attention(self.attention_norm(features), padding))
        features = features + self.convolution(features, padding)
        features = features + 0.5 * self.dropout(self.last_ffn(self.last_norm(features)))
        return self.output_norm(features)
