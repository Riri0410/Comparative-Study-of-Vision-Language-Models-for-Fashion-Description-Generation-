# BLIP Fine-Tuning for Image Captioning (`train_blip_h5.py`)

A production-grade, single-file training script for fine-tuning [BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base) on image captioning tasks using HDF5 datasets. Designed for air-gapped GPU clusters with full offline support.

---

## Features

- **Full fine-tuning** — all parameters trainable by default
- **LoRA support** — parameter-efficient fine-tuning via [PEFT](https://github.com/huggingface/peft)
- **Multi-GPU training** — via PyTorch DDP (`torchrun`)
- **Fully offline** — two-step workflow for air-gapped GPU clusters
- **Comprehensive evaluation metrics**: CIDEr, METEOR, ROUGE-L, BLEU-1–4, CLIPScore, BERTScore
- **Mixed precision** — bfloat16 AMP for faster training on modern GPUs
- **Performance-optimized** — fast image decoding, prefetching, `cudnn.benchmark`, `torch.compile` support

---

## Requirements

```bash
pip install torch torchvision transformers accelerate h5py pillow numpy tqdm
pip install pycocotools pycocoevalcap
pip install bert-score torchmetrics open_clip_torch
pip install peft                  # optional: LoRA support
pip install pillow-simd           # optional: AVX2-accelerated image ops
```

---

## Offline Workflow (Air-Gapped Clusters)

Training on GPU clusters without internet access requires a two-step setup.

### Step 1 — Download models (requires internet)

Run this on any machine with internet access:

```bash
python train_blip_h5.py --download_models \
    --offline_models_dir ./offline_models \
    --model_name Salesforce/blip-image-captioning-base
```

This creates the following directory structure:

```
offline_models/
├── blip-image-captioning-base/    # BLIP model + processor
├── roberta-large/                 # BERTScore backbone
├── clip-vit-base-patch32/         # CLIPScore (HF CLIP)
└── open_clip_ViT-B-32.bin         # CLIPScore (open_clip weights)
```

Transfer this folder to your GPU cluster.

### Step 2 — Train on GPU cluster (no internet needed)

```bash
torchrun --standalone --nproc_per_node=8 train_blip_h5.py \
    --train_h5 train.h5 \
    --val_h5 val.h5 \
    --offline_models_dir ./offline_models
```

---

## HDF5 Data Format

Your HDF5 files must contain at minimum one image dataset and the caption metadata columns.

**Default expected columns:**

| Column | Description |
|---|---|
| `images` (or similar) | Image data — JPEG/PNG bytes, raw HWC, or CHW uint8 arrays |
| `input_category` | Product/item category |
| `input_subcategory` | Subcategory |
| `input_gender` | Gender label |
| `input_department` | Department |
| `input_composition` | Material/composition |
| `input_description` | Free-text description |

The six metadata columns are concatenated into a single caption string at runtime:

```
category: X, subcategory: Y, gender: Z, department: W, composition: C, description: D
```

To use different column names, pass `--image_key` and `--caption_keys`:

```bash
python train_blip_h5.py \
    --train_h5 train.h5 --val_h5 val.h5 \
    --image_key my_images \
    --caption_keys title color material description
```

---

## Usage Examples

### Single-GPU training

```bash
python train_blip_h5.py \
    --train_h5 train.h5 \
    --val_h5 val.h5 \
    --epochs 3 \
    --batch_size 32 \
    --lr 1e-5
```

### Multi-GPU training (8 GPUs)

```bash
torchrun --standalone --nproc_per_node=8 train_blip_h5.py \
    --train_h5 train.h5 \
    --val_h5 val.h5 \
    --batch_size 32 \
    --epochs 5 \
    --lr 1e-5 \
    --h5_in_memory
```

> **Tip:** Use `--h5_in_memory` on multi-GPU runs to load the entire HDF5 file into RAM, avoiding filesystem contention across workers.

### LoRA fine-tuning

```bash
python train_blip_h5.py \
    --train_h5 train.h5 \
    --val_h5 val.h5 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05
```

### Resume from checkpoint

```bash
python train_blip_h5.py \
    --train_h5 train.h5 \
    --val_h5 val.h5 \
    --resume_from ./blip-image-captioning-base_FullFineTune_20240101_120000/ckpt_epoch2.pt
```

---

## All Arguments

### Offline Models

| Argument | Default | Description |
|---|---|---|
| `--download_models` | — | Download all models to `--offline_models_dir` and exit |
| `--offline_models_dir` | `./offline_models` | Local directory for pre-downloaded models |

### Data

| Argument | Default | Description |
|---|---|---|
| `--train_h5` | required | Path to training HDF5 file |
| `--val_h5` | required | Path to validation HDF5 file |
| `--image_key` | auto-detected | HDF5 key for the image dataset |
| `--caption_keys` | 6 default columns | HDF5 column names to concatenate as caption |
| `--h5_in_memory` | false | Load entire HDF5 into RAM (recommended for multi-GPU) |
| `--max_train_items` | None | Limit training samples (useful for debugging) |
| `--max_val_items` | None | Limit validation samples |

### Model

| Argument | Default | Description |
|---|---|---|
| `--model_name` | `Salesforce/blip-image-captioning-base` | HuggingFace model ID or local path |
| `--resume_from` | None | Path to a `.pt` checkpoint to resume training |

### Training

| Argument | Default | Description |
|---|---|---|
| `--epochs` | `3` | Number of training epochs |
| `--batch_size` | `32` | Per-GPU batch size |
| `--num_workers` | `8` | DataLoader worker processes |
| `--lr` | `1e-5` | Peak learning rate |
| `--weight_decay` | `0.01` | AdamW weight decay |
| `--warmup_ratio` | `0.03` | Fraction of steps for cosine warmup |
| `--grad_accum` | `1` | Gradient accumulation steps |
| `--max_grad_norm` | `1.0` | Gradient clipping norm |
| `--max_text_len` | `64` | Maximum tokenized caption length |
| `--resize` | None | Resize images to N×N before processing |
| `--no_amp` | false | Disable bfloat16 AMP (use full float32) |
| `--use_compile` | false | Enable `torch.compile` (PyTorch 2.0+) |
| `--seed` | `42` | Random seed |
| `--log_every` | `20` | Log training stats every N optimizer steps |

### Generation (evaluation)

| Argument | Default | Description |
|---|---|---|
| `--gen_max_new_tokens` | `32` | Max tokens to generate per caption |
| `--gen_num_beams` | `3` | Beam search width |
| `--conditional_prompt` | None | Optional text prompt prepended during generation |

### LoRA Configuration

| Argument | Default | Description |
|---|---|---|
| `--use_lora` | false | Enable LoRA fine-tuning |
| `--lora_r` | `8` | LoRA rank (higher = more capacity) |
| `--lora_alpha` | `16` | LoRA scaling factor (typically `2 × r`) |
| `--lora_dropout` | `0.1` | LoRA dropout probability |
| `--lora_target_modules` | `q_proj v_proj` | Attention modules to apply LoRA to |
| `--lora_bias` | `none` | Bias training: `none`, `all`, or `lora_only` |

---

## Output Structure

Each run creates a timestamped output directory:

```
blip-image-captioning-base_FullFineTune_20240101_120000/
├── ckpt_epoch1.pt
├── ckpt_epoch2.pt
├── ckpt_epoch3.pt
└── metrics.json
```

`metrics.json` records per-epoch training loss, timing, VRAM usage, and all evaluation metrics:

```json
{
  "model_name": "Salesforce/blip-image-captioning-base",
  "fine_tuning_strategy": "FullFineTune",
  "epochs": {
    "epoch_1": {
      "train_loss": 2.3456,
      "train_time_sec": 1820.5,
      "eval_time_sec": 312.1,
      "peak_vram_gb": 18.4,
      "metrics": {
        "BLEU_1": 0.412,
        "BLEU_4": 0.183,
        "METEOR": 0.271,
        "ROUGE_L": 0.389,
        "CIDEr": 0.952,
        "BERTScore_F1": 0.871,
        "CLIPScore": 24.6
      }
    }
  }
}
```

---

## Evaluation Metrics

| Metric | Library | Notes |
|---|---|---|
| BLEU-1 to BLEU-4 | `pycocoevalcap` | N-gram precision |
| METEOR | `pycocoevalcap` | Unigram alignment with stemming |
| ROUGE-L | `pycocoevalcap` | Longest common subsequence F1 |
| CIDEr | `pycocoevalcap` | Consensus-based caption similarity |
| BERTScore (P/R/F1) | `bert-score` | Semantic similarity via RoBERTa-large |
| CLIPScore | `torchmetrics` / `open_clip` | Vision-language alignment |
| SPICE | — | **Disabled** — requires Java and internet access |

All metrics are computed offline using locally cached models.

---

## Performance Tips

- Use `--h5_in_memory` on shared-storage clusters to avoid I/O bottlenecks during multi-GPU training.
- Increase `--num_workers` (e.g., `16`) on machines with many CPU cores.
- Use `--grad_accum` to simulate larger batch sizes without increasing VRAM (e.g., `--batch_size 16 --grad_accum 4` ≈ effective batch of 64).
- Enable `--use_compile` on PyTorch 2.0+ for ~10–20% speedup after an initial compilation overhead.
- For fast iteration and debugging, use `--max_train_items 1000 --max_val_items 200`.

---

## Notes

- **SPICE is disabled** — it requires a Java runtime and downloads files at runtime, making it incompatible with offline GPU clusters.
- On Linux, DataLoader workers use `fork` for faster startup and shared memory access.
- The validation DataLoader uses `2× batch_size` since no gradients are required, making evaluation faster.
- Checkpoint files include optimizer and scheduler state, enabling exact training resumption.
