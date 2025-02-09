"""
Tests for projector architectures.
"""

import torch
import pytest
from speechalign.projectors import (
    LinearProjector,
    MLPProjector,
    DownsamplingMLPProjector,
    QFormerProjector,
)


class TestLinearProjector:
    def test_output_shape(self):
        proj = LinearProjector(speech_dim=128, llm_dim=256)
        x = torch.randn(2, 50, 128)
        out = proj(x)
        assert out.shape == (2, 50, 256)


class TestMLPProjector:
    def test_output_shape(self):
        proj = MLPProjector(speech_dim=256, llm_dim=512)
        x = torch.randn(2, 75, 256)
        out = proj(x)
        assert out.shape == (2, 75, 512)

    def test_matches_llm_dim(self):
        for d_out in [768, 1024, 2048]:
            proj = MLPProjector(speech_dim=128, llm_dim=d_out)
            x = torch.randn(1, 10, 128)
            assert proj(x).shape[-1] == d_out


class TestDownsamplingMLP:
    def test_downsamples_time(self):
        proj = DownsamplingMLPProjector(speech_dim=128, llm_dim=256, downsample_factor=4)
        x = torch.randn(2, 80, 128)  # T=80
        out = proj(x)
        assert out.shape == (2, 20, 256)  # T=20

    def test_odd_time_length(self):
        proj = DownsamplingMLPProjector(speech_dim=64, llm_dim=128, downsample_factor=3)
        x = torch.randn(1, 10, 64)  # T=10, not divisible by 3
        out = proj(x)
        assert out.shape[0] == 1
        assert out.shape[2] == 128


class TestQFormerProjector:
    def test_fixed_output_tokens(self):
        proj = QFormerProjector(speech_dim=256, llm_dim=512, num_query_tokens=32)
        x = torch.randn(2, 75, 256)
        out = proj(x)
        assert out.shape == (2, 32, 512)

    def test_variable_input_length(self):
        proj = QFormerProjector(speech_dim=64, llm_dim=128, num_query_tokens=16)
        for T in [10, 50, 200]:
            x = torch.randn(1, T, 64)
            out = proj(x)
            assert out.shape == (1, 16, 128)
