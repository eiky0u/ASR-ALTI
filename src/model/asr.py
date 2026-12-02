import math

import torch
from torch import nn

from src.datasets.librispeech import PAD_ID
from src.model.decoder import DecoderBlock
from src.model.encoder import ConformerBlock, SinusoidalPosition, TransformerBlock
from src.transforms.features import GlobalNormalization, LogMelFeatures, padding_mask


class ConvSubsampling(nn.Module):
    def __init__(self, out_channels, kernel_sizes, strides, residuals, dropout):
        super().__init__()
        self.strides = tuple(strides)
        self.residuals = tuple(residuals)
        self.convolutions = nn.ModuleList()
        self.norms = nn.ModuleList()
        channels = 1
        for out, kernel, stride in zip(out_channels, kernel_sizes, strides):
            self.convolutions.append(nn.Conv2d(channels, out, kernel, stride, padding=kernel // 2))
            self.norms.append(nn.LayerNorm(out))
            channels = out
        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, lengths):
        features = features.unsqueeze(1)
        for conv, norm, stride, residual in zip(
            self.convolutions, self.norms, self.strides, self.residuals
        ):
            update = norm(conv(features).permute(0, 2, 3, 1))
            update = self.dropout(self.activation(update)).permute(0, 3, 1, 2)
            features = features + update if residual else update
            lengths = (lengths + stride - 1) // stride
            mask = padding_mask(lengths, features.size(2))[:, None, :, None]
            features = features.masked_fill(mask, 0)
        return features.permute(0, 2, 3, 1).flatten(2), lengths


class ASRModel(nn.Module):
    def __init__(
        self, vocab_size, encoder_module, input_size, d_model, nhead,
        num_encoder_layers, num_decoder_layers, d_ffn, frontend,
        dropout=0.1, normalize_until_epoch=4, convolution_kernel=31,
    ):
        super().__init__()
        self.features = LogMelFeatures()
        self.normalizer = GlobalNormalization(80, normalize_until_epoch)
        self.cnn = ConvSubsampling(**frontend, dropout=dropout)
        self.input_projection = nn.Linear(input_size, d_model)
        self.position = SinusoidalPosition(d_model)
        self.encoder_module = encoder_module
        block_args = (d_model, nhead, d_ffn, dropout)
        if encoder_module == "conformer":
            blocks = [ConformerBlock(*block_args, convolution_kernel) for _ in range(num_encoder_layers)]
        elif encoder_module == "transformer":
            blocks = [TransformerBlock(*block_args) for _ in range(num_encoder_layers)]
        else:
            raise ValueError(f"Unsupported encoder: {encoder_module}")
        self.encoder = nn.ModuleList(blocks)
        self.encoder_norm = nn.LayerNorm(d_model)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.embedding_scale = math.sqrt(d_model)
        self.decoder = nn.ModuleList(
            [DecoderBlock(*block_args) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ctc_head = nn.Linear(d_model, vocab_size)
        self.decoder_head = nn.Linear(d_model, vocab_size)

    def encode(self, waveforms, waveform_lengths, epoch=1, feature_augment=None):
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            features, lengths = self.features(waveforms.float(), waveform_lengths)
            features = self.normalizer(features, lengths, epoch)
            if feature_augment is not None:
                features = feature_augment(features, lengths)

        features, lengths = self.cnn(features, lengths)
        padding = padding_mask(lengths, features.size(1))
        features = self.input_projection(features)
        if self.encoder_module == "transformer":
            steps = torch.arange(features.size(1), device=features.device)
            features = features + self.position(steps).to(features.dtype)
        features = self.dropout(features)
        for block in self.encoder:
            features = block(features, padding)
        return self.encoder_norm(features), lengths

    def decode(self, inputs, states, lengths):
        steps = torch.arange(inputs.size(1), device=inputs.device)
        embeddings = self.embedding(inputs) * self.embedding_scale
        embeddings = self.dropout(embeddings + self.position(steps).to(embeddings.dtype))
        causal_mask = steps[None, :] > steps[:, None]
        target_padding = inputs.eq(PAD_ID)
        memory_padding = padding_mask(lengths, states.size(1))
        for block in self.decoder:
            embeddings = block(embeddings, states, causal_mask, target_padding, memory_padding)
        return self.decoder_head(self.decoder_norm(embeddings))

    def forward(
        self, waveforms, waveform_lengths, decoder_inputs=None,
        epoch=1, feature_augment=None, **kwargs,
    ):
        states, lengths = self.encode(waveforms, waveform_lengths, epoch, feature_augment)
        outputs = {
            "ctc_logits": self.ctc_head(states),
            "encoder_states": states,
            "encoder_lengths": lengths,
        }
        if decoder_inputs is not None:
            outputs["decoder_logits"] = self.decode(decoder_inputs, states, lengths)
        return outputs
