#!/usr/bin/env python3
"""
Train a SpeechAlign projector to align a speech tokenizer with a frozen LLM.

Only the projector (and optional LoRA) is trained. The LLM is frozen.

Usage:
    python scripts/train_align.py \
        --llm Qwen/Qwen2-7B \
        --manifest /path/to/train.jsonl \
        --output-dir runs/speechalign_qwen2 \
        --projector mlp \
        --epochs 3 \
        --batch-size 8 \
        --lora
"""

import argparse
import logging
import os
import sys

import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer
from speechalign.model import SpeechAlignModel
from speechalign.tokenizer_wrapper import EncodecTokenizer
from speechalign.data import get_dataloader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default="Qwen/Qwen2-1.5B")
    p.add_argument("--manifest", required=True)
    p.add_argument("--val-manifest", default=None)
    p.add_argument("--output-dir", default="runs/speechalign")
    p.add_argument("--projector", choices=["linear", "mlp", "downsampling_mlp", "qformer"], default="mlp")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-audio-duration", type=float, default=30.0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Speech tokenizer
    speech_tokenizer = EncodecTokenizer(num_codebooks=8, device=str(device))

    # Load LLM tokenizer for text processing
    text_tokenizer = AutoTokenizer.from_pretrained(args.llm, use_fast=True)
    if text_tokenizer.pad_token is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    # Build model
    model = SpeechAlignModel(
        llm_name=args.llm,
        speech_tokenizer=speech_tokenizer,
        projector_type=args.projector,
        use_lora=args.lora,
        lora_rank=args.lora_rank,
        load_in_4bit=args.load_4bit,
        device=str(device),
    )

    trainable_params = model.trainable_parameters()
    n_trainable = sum(p.numel() for p in trainable_params)
    logger.info(f"Trainable parameters: {n_trainable:,}")

    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scaler = GradScaler()

    train_loader = get_dataloader(
        manifest_path=args.manifest,
        tokenizer=text_tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_audio_duration=args.max_audio_duration,
        augment=True,
    )

    step = 0
    for epoch in range(args.epochs):
        model.projector.train()
        if args.lora:
            model.llm.train()

        for batch in train_loader:
            waveform = batch["waveform"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast():
                out = model(waveform, input_ids, attention_mask, labels)
                loss = out["loss"]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            if step % args.log_every == 0:
                logger.info(f"Epoch {epoch} Step {step} | loss={loss.item():.4f}")

        ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch}.pt")
        torch.save({
            "projector": model.projector.state_dict(),
            "epoch": epoch,
            "step": step,
        }, ckpt_path)
        logger.info(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
