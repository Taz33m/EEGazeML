"""Inference-only adaptation of Wang et al.'s MIT-licensed CBraMod.

Reference revision b9e961003214326972c567eff390e75b0287e32a, files
models/cbramod.py and models/criss_cross_transformer.py. See LICENSE.upstream.
Only the frozen, unmasked path is implemented. No remote code is imported.
"""

import hashlib
import io
from pathlib import Path

import torch
from torch import nn

REVISION = "500543c7e30bda1b22bfd51a49301b238dee21fd"
SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
SIZE = 19_775_842


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        # Register the unused mask token to validate the whole checkpoint strictly.
        self.mask_encoding = nn.Parameter(torch.zeros(200), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, (1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(nn.Linear(101, 200))
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(200, 200, (19, 7), padding=(9, 3), groups=200)
        )

    def forward(self, patches):
        batch, channels, seconds, points = patches.shape
        rows = patches.reshape(batch, 1, channels * seconds, points)
        temporal = self.proj_in(rows).transpose(1, 2).reshape_as(patches)
        spectra = torch.fft.rfft(rows.reshape(-1, points), norm="forward").abs()
        tokens = temporal + self.spectral_proj(
            spectra.reshape(batch, channels, seconds, 101)
        )
        positions = self.positional_encoding(tokens.permute(0, 3, 1, 2))
        return tokens + positions.permute(0, 2, 3, 1)


class CrissCrossLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(100, 4, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(100, 4, batch_first=True)
        self.linear1 = nn.Linear(200, 800)
        self.linear2 = nn.Linear(800, 200)
        self.norm1 = nn.LayerNorm(200)
        self.norm2 = nn.LayerNorm(200)

    def forward(self, tokens):
        batch, channels, seconds, _ = tokens.shape
        spatial, temporal = self.norm1(tokens).chunk(2, dim=-1)
        spatial = spatial.transpose(1, 2).reshape(batch * seconds, channels, 100)
        temporal = temporal.reshape(batch * channels, seconds, 100)
        spatial = self.self_attn_s(spatial, spatial, spatial, need_weights=False)[0]
        temporal = self.self_attn_t(temporal, temporal, temporal, need_weights=False)[0]
        mixed = torch.cat(
            [
                spatial.reshape(batch, seconds, channels, 100).transpose(1, 2),
                temporal.reshape(batch, channels, seconds, 100),
            ],
            dim=-1,
        )
        residual = tokens + mixed
        return residual + self.linear2(
            nn.functional.gelu(self.linear1(self.norm2(residual)))
        )


class FrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = PatchEmbedding()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(CrissCrossLayer() for _ in range(12))
        # Registered for strict weight loading, bypassed for transfer.
        self.proj_out = nn.Sequential(nn.Linear(200, 200))

    def forward(self, patches):
        tokens = self.patch_embedding(patches)
        for layer in self.encoder.layers:
            tokens = layer(tokens)
        return tokens


def load_encoder(checkpoint):
    """Verify the exact bytes that will be decoded by the weights-only loader."""
    with Path(checkpoint).open("rb") as file:
        payload = file.read(SIZE + 1)
    if len(payload) != SIZE or hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError(
            "Expected the pinned weighting666/CBraMod pretrained checkpoint."
        )
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    model = FrozenEncoder()
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()
