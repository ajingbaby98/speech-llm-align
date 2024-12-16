"""
Dataset utilities for SpeechAlign training.
Supports standard speech-transcript datasets (LibriSpeech, AISHELL, Common Voice).
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader


class SpeechTextDataset(Dataset):
    """
    Dataset for speech-to-text alignment training.
    Expects a JSONL file where each line is:
        {"audio_path": "...", "text": "..."}

    Args:
        manifest_path: path to JSONL manifest
        tokenizer: HuggingFace tokenizer for text processing
        max_audio_duration: max audio length in seconds
        max_text_length: max text token length
        sample_rate: target sample rate
    """

    def __init__(
        self,
        manifest_path: str,
        tokenizer,
        max_audio_duration: float = 30.0,
        max_text_length: int = 256,
        sample_rate: int = 24000,
        augment: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_audio_duration = max_audio_duration
        self.max_text_length = max_text_length
        self.sample_rate = sample_rate
        self.augment = augment

        self.samples = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

        print(f"SpeechTextDataset: {len(self.samples)} samples from {manifest_path}")

    def _load_audio(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)
        max_samples = int(self.max_audio_duration * self.sample_rate)
        return wav[:max_samples]

    def _augment_audio(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.3:
            gain = 10 ** (random.uniform(-3, 3) / 20)
            wav = wav * gain
        return wav.clamp(-1.0, 1.0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        wav = self._load_audio(sample["audio_path"])
        if self.augment:
            wav = self._augment_audio(wav)

        text = sample["text"]
        tokenized = self.tokenizer(
            text,
            max_length=self.max_text_length,
            truncation=True,
            return_tensors="pt",
        )

        return {
            "waveform": wav,
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "text": text,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Pad sequences in a batch to the same length."""
    max_audio_len = max(b["waveform"].shape[-1] for b in batch)
    max_text_len = max(b["input_ids"].shape[-1] for b in batch)

    waveforms = torch.stack([
        torch.nn.functional.pad(b["waveform"], (0, max_audio_len - b["waveform"].shape[-1]))
        for b in batch
    ])

    input_ids = torch.stack([
        torch.nn.functional.pad(b["input_ids"], (0, max_text_len - b["input_ids"].shape[-1]), value=0)
        for b in batch
    ])

    attention_masks = torch.stack([
        torch.nn.functional.pad(b["attention_mask"], (0, max_text_len - b["attention_mask"].shape[-1]), value=0)
        for b in batch
    ])

    labels = input_ids.clone()
    labels[attention_masks == 0] = -100

    return {
        "waveform": waveforms,
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
    }


def get_dataloader(
    manifest_path: str,
    tokenizer,
    batch_size: int = 8,
    sample_rate: int = 24000,
    max_audio_duration: float = 30.0,
    max_text_length: int = 256,
    num_workers: int = 4,
    shuffle: bool = True,
    augment: bool = False,
) -> DataLoader:
    dataset = SpeechTextDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        max_audio_duration=max_audio_duration,
        max_text_length=max_text_length,
        sample_rate=sample_rate,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
