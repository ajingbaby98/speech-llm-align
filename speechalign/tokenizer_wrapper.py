"""
Unified wrapper for speech tokenizers.

All tokenizers implement the same interface:
    encode(waveform) → codes [B, K, T]
    embed(codes) → embeddings [B, T, D]  (continuous, before projector)

This abstraction allows swapping tokenizers without changing the projector
or training code.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn


class BaseSpeechTokenizer(ABC):
    """
    Abstract interface for speech tokenizers.
    Provides both discrete codes and continuous embeddings.
    """

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimension of the continuous embedding space."""
        ...

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        ...

    @property
    @abstractmethod
    def token_rate(self) -> float:
        """Frames per second."""
        ...

    @abstractmethod
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Encode to discrete tokens.

        Args:
            waveform: [B, T] float, normalized to [-1, 1]

        Returns:
            codes: [B, K, T_down] integer tensor
        """
        ...

    @abstractmethod
    def embed(self, codes: torch.Tensor) -> torch.Tensor:
        """
        Map discrete codes to continuous embeddings.

        Args:
            codes: [B, K, T_down]

        Returns:
            embeddings: [B, T_down, D]
        """
        ...

    def encode_and_embed(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns both codes and embeddings."""
        codes = self.encode(waveform)
        embs = self.embed(codes)
        return codes, embs


class EncodecTokenizer(BaseSpeechTokenizer):
    """
    EnCodec-based speech tokenizer.
    Uses HuggingFace transformers model and extracts encoder hidden states.
    """

    def __init__(
        self,
        model_name: str = "facebook/encodec-24khz",
        num_codebooks: int = 8,
        device: Optional[str] = None,
    ):
        self._model_name = model_name
        self._num_codebooks = num_codebooks
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._processor = None

    def _load(self):
        from transformers import EncodecModel, AutoProcessor
        self._model = EncodecModel.from_pretrained(self._model_name).to(self._device)
        self._processor = AutoProcessor.from_pretrained(self._model_name)
        self._model.eval()

    @property
    def embedding_dim(self) -> int:
        return 128 * self._num_codebooks  # sum of codebook embeddings

    @property
    def sample_rate(self) -> int:
        return 24000

    @property
    def token_rate(self) -> float:
        return 75.0

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            self._load()
        waveform = waveform.to(self._device)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        inputs = {"input_values": waveform.unsqueeze(1)}
        encoded = self._model.encode(**inputs, bandwidth=6.0)
        codes = encoded.audio_codes.squeeze(0)[:, :self._num_codebooks, :]
        return codes.cpu()

    @torch.no_grad()
    def embed(self, codes: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            self._load()
        codes = codes.to(self._device)
        # Get embeddings from codebook lookup: [B, K, T, D] → [B, T, K*D]
        all_embs = []
        for k in range(codes.shape[1]):
            emb = self._model.quantizer.layers[k].codebook(codes[:, k, :])  # [B, T, D]
            all_embs.append(emb)
        embeddings = torch.cat(all_embs, dim=-1)  # [B, T, K*D]
        return embeddings.cpu()


class HuBERTTokenizer(BaseSpeechTokenizer):
    """
    HuBERT-based semantic speech tokenizer.
    Uses k-means clustering of HuBERT features to get discrete tokens.
    """

    def __init__(
        self,
        model_name: str = "facebook/hubert-base-ls960",
        layer: int = 6,
        n_clusters: int = 200,
        kmeans_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self._model_name = model_name
        self._layer = layer
        self._n_clusters = n_clusters
        self._kmeans_path = kmeans_path
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._kmeans = None

    @property
    def embedding_dim(self) -> int:
        return 768  # HuBERT base hidden size

    @property
    def sample_rate(self) -> int:
        return 16000

    @property
    def token_rate(self) -> float:
        return 50.0  # HuBERT outputs 50 frames/sec at 16kHz

    def _load_model(self):
        from transformers import HubertModel

        self._model = HubertModel.from_pretrained(self._model_name).to(self._device)
        self._model.eval()

    def _load_kmeans(self):
        import joblib
        if self._kmeans_path:
            self._kmeans = joblib.load(self._kmeans_path)

    @torch.no_grad()
    def _extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            self._load_model()
        waveform = waveform.to(self._device)
        out = self._model(waveform, output_hidden_states=True)
        feats = out.hidden_states[self._layer]  # [B, T, 768]
        return feats.cpu()

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._kmeans is None:
            self._load_kmeans()
        feats = self._extract_features(waveform)  # [B, T, 768]
        B, T, D = feats.shape
        flat = feats.reshape(-1, D).numpy()
        codes = self._kmeans.predict(flat)
        codes_t = torch.from_numpy(codes).reshape(B, 1, T)  # [B, 1, T]
        return codes_t

    def embed(self, codes: torch.Tensor) -> torch.Tensor:
        # For HuBERT tokens, embed via lookup in a trainable table
        # (this is used by downstream SpeechAlign projectors)
        raise NotImplementedError("HuBERT embed() requires a trainable codebook embedding table")
