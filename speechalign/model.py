"""
SpeechAlign model: frozen LLM + trainable projector + optional LoRA.

The core idea: keep the LLM frozen, only train the projector (and
optionally a small LoRA adapter in the LLM). This makes training
fast and avoids catastrophic forgetting.

Supports:
  - LLaMA 2/3, Qwen2, Mistral (any CausalLM via transformers)
  - 4-bit quantization via bitsandbytes
  - LoRA fine-tuning via PEFT
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .projectors import LinearProjector, MLPProjector, DownsamplingMLPProjector, QFormerProjector
from .tokenizer_wrapper import BaseSpeechTokenizer

logger = logging.getLogger(__name__)

PROJECTOR_TYPES = {
    "linear": LinearProjector,
    "mlp": MLPProjector,
    "downsampling_mlp": DownsamplingMLPProjector,
    "qformer": QFormerProjector,
}


def build_projector(projector_type: str, speech_dim: int, llm_dim: int, **kwargs) -> nn.Module:
    if projector_type not in PROJECTOR_TYPES:
        raise ValueError(f"Unknown projector: {projector_type}. Options: {list(PROJECTOR_TYPES.keys())}")
    cls = PROJECTOR_TYPES[projector_type]
    return cls(speech_dim=speech_dim, llm_dim=llm_dim, **kwargs)


class SpeechAlignModel(nn.Module):
    """
    Speech-conditioned LLM with cross-modal projector alignment.

    Architecture:
        Speech → SpeechTokenizer → Embeddings
        Embeddings → Projector → LLM-space tokens
        [LLM-space tokens] + [Text tokens] → Frozen LLM → Text output

    Training:
        Only the projector (and optional LoRA) trains. The LLM stays frozen.
    """

    def __init__(
        self,
        llm_name: str,
        speech_tokenizer: BaseSpeechTokenizer,
        projector_type: str = "mlp",
        projector_kwargs: Optional[dict] = None,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        load_in_4bit: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.llm_name = llm_name
        self.speech_tokenizer = speech_tokenizer
        self.use_lora = use_lora

        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load LLM
        logger.info(f"Loading LLM: {llm_name}")
        quantization_config = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            device_map=self._device if not load_in_4bit else "auto",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, use_fast=True)

        # Freeze LLM
        for param in self.llm.parameters():
            param.requires_grad_(False)

        # Optional LoRA
        if use_lora:
            self._apply_lora(lora_rank, lora_alpha, lora_dropout)

        # Get LLM embedding dim
        llm_dim = self.llm.config.hidden_size

        # Build projector
        proj_kwargs = projector_kwargs or {}
        self.projector = build_projector(
            projector_type,
            speech_dim=speech_tokenizer.embedding_dim,
            llm_dim=llm_dim,
            **proj_kwargs,
        )

    def _apply_lora(self, rank: int, alpha: float, dropout: float):
        try:
            from peft import get_peft_model, LoraConfig, TaskType
        except ImportError:
            raise ImportError("Install peft: pip install peft")

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        )
        self.llm = get_peft_model(self.llm, lora_config)
        logger.info(f"Applied LoRA (rank={rank}, alpha={alpha})")
        trainable = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        logger.info(f"LoRA trainable params: {trainable:,}")

    def trainable_parameters(self):
        """Returns all trainable parameters (projector + optional LoRA)."""
        return list(self.projector.parameters()) + [
            p for p in self.llm.parameters() if p.requires_grad
        ]

    def embed_speech(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Encode speech and project to LLM space.

        Args:
            waveform: [B, T] audio waveform

        Returns:
            speech_embs: [B, T_down, D_llm]
        """
        _, speech_feats = self.speech_tokenizer.encode_and_embed(waveform)
        speech_feats = speech_feats.to(next(self.projector.parameters()).dtype)
        return self.projector(speech_feats)

    def forward(
        self,
        waveform: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Forward pass for training.

        The speech tokens are prepended to the text tokens in the LLM input.

        Args:
            waveform: [B, T] float audio
            input_ids: [B, L] text token ids (typically the transcript or response)
            attention_mask: [B, L] attention mask for text
            labels: [B, L] language modeling labels (text portion only)

        Returns:
            dict with loss and logits
        """
        speech_embs = self.embed_speech(waveform)  # [B, T_s, D]

        # Get text embeddings from LLM
        text_embs = self.llm.get_input_embeddings()(input_ids)  # [B, L, D]

        # Concatenate speech + text in embedding space
        combined_embs = torch.cat([speech_embs, text_embs], dim=1)  # [B, T_s + L, D]

        # Extend attention mask
        if attention_mask is not None:
            speech_mask = torch.ones(
                speech_embs.shape[0], speech_embs.shape[1],
                device=attention_mask.device, dtype=attention_mask.dtype
            )
            combined_mask = torch.cat([speech_mask, attention_mask], dim=1)
        else:
            combined_mask = None

        # Extend labels: mask out speech token positions
        if labels is not None:
            ignore_labels = torch.full(
                (speech_embs.shape[0], speech_embs.shape[1]),
                fill_value=-100,
                device=labels.device, dtype=labels.dtype,
            )
            combined_labels = torch.cat([ignore_labels, labels], dim=1)
        else:
            combined_labels = None

        outputs = self.llm(
            inputs_embeds=combined_embs,
            attention_mask=combined_mask,
            labels=combined_labels,
        )
        return {
            "loss": outputs.loss,
            "logits": outputs.logits,
        }

    @torch.no_grad()
    def generate(
        self,
        waveform: torch.Tensor,
        prompt_ids: Optional[torch.Tensor] = None,
        max_new_tokens: int = 200,
        **generate_kwargs,
    ) -> torch.Tensor:
        """
        Generate text from speech input.

        Args:
            waveform: [B, T] audio
            prompt_ids: optional text prompt token ids [B, L]
            max_new_tokens: max tokens to generate

        Returns:
            generated_ids: [B, L_out]
        """
        speech_embs = self.embed_speech(waveform)  # [B, T_s, D]

        if prompt_ids is not None:
            text_embs = self.llm.get_input_embeddings()(prompt_ids)
            combined_embs = torch.cat([speech_embs, text_embs], dim=1)
        else:
            combined_embs = speech_embs

        return self.llm.generate(
            inputs_embeds=combined_embs,
            max_new_tokens=max_new_tokens,
            **generate_kwargs,
        )
