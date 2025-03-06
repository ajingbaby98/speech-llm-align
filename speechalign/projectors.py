"""
Cross-modal projector architectures for mapping speech representations
to the LLM embedding space.

Four designs available:
  - LinearProjector: simple linear + LayerNorm (baseline)
  - MLPProjector: 2-layer MLP with GELU (recommended)
  - DownsamplingMLPProjector: MLP with temporal reduction
  - QFormerProjector: learnable query tokens with cross-attention
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearProjector(nn.Module):
    """
    Simplest projector: Linear + LayerNorm.
    Fast to train, decent quality. Good as a baseline.
    """

    def __init__(self, speech_dim: int, llm_dim: int):
        super().__init__()
        self.proj = nn.Linear(speech_dim, llm_dim)
        self.norm = nn.LayerNorm(llm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D_speech] → [B, T, D_llm]"""
        return self.norm(self.proj(x))


class MLPProjector(nn.Module):
    """
    2-layer MLP projector with GELU activation.
    Standard choice, balances quality and training efficiency.
    """

    def __init__(self, speech_dim: int, llm_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(speech_dim, llm_dim)

        self.net = nn.Sequential(
            nn.LayerNorm(speech_dim),
            nn.Linear(speech_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D_speech] → [B, T, D_llm]"""
        return self.net(x)


class DownsamplingMLPProjector(nn.Module):
    """
    MLP projector with temporal downsampling.
    Concatenates adjacent frames before projecting, reducing sequence length.
    """

    def __init__(self, speech_dim: int, llm_dim: int, downsample_factor: int = 2):
        super().__init__()
        self.downsample_factor = downsample_factor
        in_dim = speech_dim * downsample_factor
        hidden_dim = max(in_dim, llm_dim)

        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D_speech] → [B, T//k, D_llm]"""
        B, T, D = x.shape
        k = self.downsample_factor
        if T % k != 0:
            pad = k - T % k
            x = F.pad(x, (0, 0, 0, pad))
            T = x.shape[1]
        x = x.reshape(B, T // k, D * k)
        return self.net(x)


class QFormerProjector(nn.Module):
    """
    Q-Former style projector with learnable query tokens.
    Compresses speech to a fixed number of LLM-compatible tokens.
    """

    def __init__(
        self,
        speech_dim: int,
        llm_dim: int,
        num_query_tokens: int = 32,
        num_heads: int = 8,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_query_tokens = num_query_tokens
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, llm_dim))
        nn.init.normal_(self.query_tokens, std=0.02)

        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(llm_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norm_layers = nn.ModuleList([nn.LayerNorm(llm_dim) for _ in range(num_layers)])
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(llm_dim, llm_dim * 4),
                nn.GELU(),
                nn.Linear(llm_dim * 4, llm_dim),
            )
            for _ in range(num_layers)
        ])
        self.ffn_norm_layers = nn.ModuleList([nn.LayerNorm(llm_dim) for _ in range(num_layers)])
        self.speech_proj = nn.Linear(speech_dim, llm_dim) if speech_dim != llm_dim else nn.Identity()

    def forward(self, speech_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            speech_feats: [B, T, D_speech]

        Returns:
            [B, num_query_tokens, D_llm]
        """
        B = speech_feats.shape[0]
        kv = self.speech_proj(speech_feats)
        q = self.query_tokens.expand(B, -1, -1)

        for cross_attn, norm, ffn, ffn_norm in zip(
            self.cross_attn_layers, self.norm_layers, self.ffn_layers, self.ffn_norm_layers
        ):
            attn_out, _ = cross_attn(q, kv, kv)
            q = norm(q + attn_out)
            q = ffn_norm(q + ffn(q))

        return q
