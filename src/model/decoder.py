from torch import nn

from src.model.encoder import feed_forward


class DecoderBlock(nn.Module):
    """Pre-normalized autoregressive decoder with encoder cross-attention."""

    def __init__(self, d_model, heads, d_ffn, dropout):
        super().__init__()
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attention = nn.MultiheadAttention(d_model, heads, dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(d_model, heads, dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = feed_forward(d_model, d_ffn, dropout, nn.GELU)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, memory, causal_mask, target_padding, memory_padding):
        normalized = self.self_norm(inputs)
        update, _ = self.self_attention(
            normalized, normalized, normalized, attn_mask=causal_mask,
            key_padding_mask=target_padding, need_weights=False,
        )
        decoded = inputs + self.dropout(update)
        update, _ = self.cross_attention(
            self.cross_norm(decoded), memory, memory,
            key_padding_mask=memory_padding, need_weights=False,
        )
        decoded = decoded + self.dropout(update)
        return decoded + self.dropout(self.ffn(self.ffn_norm(decoded)))
