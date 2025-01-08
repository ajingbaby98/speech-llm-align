#!/usr/bin/env python3
"""
ASR inference using SpeechAlign model.

Usage:
    python scripts/inference_asr.py \
        --llm Qwen/Qwen2-1.5B \
        --projector-ckpt runs/speechalign/epoch_2.pt \
        --audio input.wav
"""

import argparse
import os
import sys

import torch
import torchaudio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer
from speechalign.model import SpeechAlignModel
from speechalign.tokenizer_wrapper import EncodecTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default="Qwen/Qwen2-1.5B")
    p.add_argument("--projector-ckpt", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--prompt", default="Transcribe the following speech:")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)

    speech_tokenizer = EncodecTokenizer(num_codebooks=8, device=str(device))
    text_tokenizer = AutoTokenizer.from_pretrained(args.llm)

    model = SpeechAlignModel(
        llm_name=args.llm,
        speech_tokenizer=speech_tokenizer,
        projector_type="mlp",
        device=str(device),
    )

    ckpt = torch.load(args.projector_ckpt, map_location=device)
    model.projector.load_state_dict(ckpt["projector"])
    model.eval()

    wav, sr = torchaudio.load(args.audio)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != 24000:
        wav = torchaudio.functional.resample(wav, sr, 24000)
    wav = wav.squeeze(0).to(device)

    prompt_ids = text_tokenizer.encode(args.prompt, return_tensors="pt").to(device)
    generated = model.generate(
        wav.unsqueeze(0),
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
    )
    text = text_tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Output: {text}")


if __name__ == "__main__":
    main()
