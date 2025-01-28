"""
Evaluation utilities for SpeechAlign: compute WER on test sets.
"""

import json
import logging
from typing import List, Optional
from pathlib import Path

import torch
import torchaudio

logger = logging.getLogger(__name__)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word error rate between reference and hypothesis."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0.0 if m == 0 else float("inf")

    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + cost)
    return d[n][m] / n


@torch.no_grad()
def evaluate_asr(
    model,
    text_tokenizer,
    manifest_path: str,
    device: str = "cpu",
    max_samples: Optional[int] = None,
    prompt: str = "Transcribe the following speech:",
) -> dict:
    """
    Evaluate ASR performance (WER) on a manifest.

    Returns:
        dict with 'wer', 'num_samples', 'errors'
    """
    model.eval()
    device_t = torch.device(device)

    with open(manifest_path) as f:
        samples = [json.loads(l) for l in f if l.strip()]

    if max_samples:
        samples = samples[:max_samples]

    wers = []
    prompt_ids = text_tokenizer.encode(prompt, return_tensors="pt").to(device_t)

    for sample in samples:
        wav, sr = torchaudio.load(sample["audio_path"])
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != 24000:
            wav = torchaudio.functional.resample(wav, sr, 24000)
        wav = wav.squeeze(0).to(device_t)

        generated = model.generate(
            wav.unsqueeze(0),
            prompt_ids=prompt_ids,
            max_new_tokens=256,
        )
        transcript = text_tokenizer.decode(generated[0], skip_special_tokens=True)
        # strip the prompt from output
        prompt_text = text_tokenizer.decode(prompt_ids[0], skip_special_tokens=True)
        if transcript.startswith(prompt_text):
            transcript = transcript[len(prompt_text):].strip()

        ref = sample.get("text", "")
        wer = compute_wer(ref, transcript)
        wers.append(wer)

    mean_wer = sum(wers) / len(wers) if wers else float("inf")
    logger.info(f"WER on {manifest_path}: {mean_wer:.3%} ({len(wers)} samples)")

    return {
        "wer": mean_wer,
        "num_samples": len(wers),
    }
