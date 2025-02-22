# SpeechAlign

Official implementation of "SpeechAlign: Efficient Cross-Modal Alignment for Speech-LLM Integration"

A lightweight toolkit for bridging arbitrary speech tokenizers to frozen large language models. Train only the cross-modal projector (and optionally a small LoRA adapter) — the LLM stays frozen throughout. Works with any CausalLM from HuggingFace and multiple speech tokenizers.

## Abstract

Integrating speech understanding into LLMs typically requires either full fine-tuning (expensive) or task-specific adapters (limited generalization). SpeechAlign proposes a minimal alignment framework: a cross-modal projector maps speech token embeddings into the LLM's input space, enabling speech-conditioned generation with as few as 2–3 hours of training on a single GPU.

We evaluate four projector architectures (Linear, MLP, Downsampling-MLP, Q-Former) across EnCodec and HuBERT tokenizers on LibriSpeech and AISHELL-1, finding that the Downsampling-MLP with 2× temporal reduction achieves the best WER-vs-compute tradeoff.

## Supported Configurations

**Speech Tokenizers**
- EnCodec (24kHz, 8 codebooks)
- HuBERT + k-means (more to come)

**Projector Types**
| Type | Params | Notes |
|:-----|:-------|:------|
| `linear` | ~2M | Fastest to train, decent quality |
| `mlp` | ~5M | Recommended default |
| `downsampling_mlp` | ~6M | Reduces token count before LLM; best efficiency |
| `qformer` | ~20M | Best quality, highest compute |

**LLMs**
Any HuggingFace `AutoModelForCausalLM` — tested with Qwen2-1.5B, Qwen2-7B, LLaMA-3.2-3B.

## Install

```bash
git clone https://github.com/ajingbaby98/speech-llm-align
cd speech-llm-align
pip install -r requirements.txt
```

## Train

```bash
python scripts/train_align.py \
    --llm Qwen/Qwen2-1.5B \
    --manifest /path/to/train.jsonl \
    --projector mlp \
    --epochs 3 \
    --batch-size 8 \
    --device cuda
```

With LoRA (more parameters, but better performance):
```bash
python scripts/train_align.py \
    --llm meta-llama/Llama-3.2-3B \
    --manifest /path/to/train.jsonl \
    --projector qformer \
    --lora --lora-rank 16 \
    --load-4bit
```

The manifest file is a JSONL where each line is:
```json
{"audio_path": "/path/to/audio.wav", "text": "reference transcript"}
```

## Inference

```python
from transformers import AutoTokenizer
from speechalign.model import SpeechAlignModel
from speechalign.tokenizer_wrapper import EncodecTokenizer
import torch, torchaudio

speech_tok = EncodecTokenizer(num_codebooks=8)
model = SpeechAlignModel("Qwen/Qwen2-1.5B", speech_tok, projector_type="mlp")

ckpt = torch.load("runs/epoch_2.pt")
model.projector.load_state_dict(ckpt["projector"])
model.eval()

wav, sr = torchaudio.load("audio.wav")
with torch.no_grad():
    generated = model.generate(wav, max_new_tokens=200)
text_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B")
print(text_tok.decode(generated[0], skip_special_tokens=True))
```

## Results

LibriSpeech test-clean, Qwen2-1.5B + EnCodec-8cb:

| Projector | LoRA | WER ↓ | Train time (3 epochs, 1×A100) |
|:----------|:-----|:------|:------------------------------|
| Linear | ✗ | 18.4% | ~1.5h |
| MLP | ✗ | 14.7% | ~2.0h |
| Downsampling-MLP (2×) | ✗ | 13.2% | ~2.2h |
| Q-Former | ✗ | 12.8% | ~3.5h |
| MLP | ✓ (r=16) | 11.9% | ~2.8h |

*Results may vary. The LLM is fully frozen in all runs without LoRA.*

## License

Apache 2.0
