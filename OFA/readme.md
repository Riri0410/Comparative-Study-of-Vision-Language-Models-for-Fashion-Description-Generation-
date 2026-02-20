# OFA Fine-Tuning on FashionGen — Complete Cluster Guide

> **Model:** OFA (`OFA-Sys/ofa-base`) — image captioning for fashion.
> **Task:** Generate structured fashion captions from FashionGen HDF5 data.
> **Cluster:** MLP / Edinburgh Informatics (`mlp.inf.ed.ac.uk`), partition `ICF-Free`.

---

## Critical: OFA Requires a Custom transformers Fork

OFA is **NOT** included in standard HuggingFace `transformers`. You must install the
OFA-specific fork before any of the commands below will work:

```bash
# On the HEAD NODE (requires internet)
git clone --single-branch --branch feature/add_transformers \
    https://github.com/OFA-Sys/OFA.git
pip install OFA/transformers/
```

This replaces your `transformers` installation with one that registers
`OFATokenizer` and `OFAForConditionalGeneration`. Standard HuggingFace models
(BERT, CLIP, RoBERTa used for metrics) continue to work — only the OFA model
class is changed.

---

## Quick Start — Copy-Paste Commands

> Assumes you have completed the one-time setup (Sections 3–7).
> All commands run from the compute node in the `dataset/` directory with `conda activate mls`.

```bash
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

### Mode 1 — Train only (no evaluation, saves checkpoints each epoch)
> Use this when you want to train fast without the memory cost of evaluation.
> Evaluate separately afterwards with Mode 2.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --model_name OFA-Sys/ofa-base \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 4 \
  --lr 1e-5 \
  --grad_accum 4 \
  --train_only
```

Add `--freeze_encoder` to freeze only the image encoder (FrozenEncoder strategy).
Add `--use_lora` for parameter-efficient fine-tuning with LoRA.

---

### Mode 2 — Evaluate a saved checkpoint (single process, no torchrun)
> Run this after Mode 1 for each epoch checkpoint you want to score.
> Saves `eval_epochN.json` next to the checkpoint file.

```bash
python train_ofa_h5.py \
  --eval_only \
  --checkpoint ./ofa-base_FullFineTune_TIMESTAMP/ckpt_epoch5.pt \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --batch_size 8 \
  --num_workers 4
```

---

### Mode 3 — Train + evaluate together (use only if no OOM)
> Runs evaluation after every epoch. Requires both `--train_h5` and `--val_h5`.
> If this causes OOM, use Mode 1 + Mode 2 instead.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --model_name OFA-Sys/ofa-base \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 4 \
  --lr 1e-5 \
  --grad_accum 4
```

---

### Mode 4 — Check all metrics work before training
> Generates captions for 64 val samples and runs all metrics.
> Prints `[PASS]` / `[FAIL]` for each metric. Run once after arriving on the compute node.

```bash
python train_ofa_h5.py \
  --check_metrics \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models
```

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Connect to the Cluster](#2-connect-to-the-cluster)
3. [Install Dependencies (Head Node)](#3-install-dependencies-head-node)
4. [Prepare Offline Assets (Head Node)](#4-prepare-offline-assets-head-node)
5. [Check Available Resources](#5-check-available-resources)
6. [Allocate a Compute Node](#6-allocate-a-compute-node)
7. [Copy Dataset to RAM `/dev/shm`](#7-copy-dataset-to-ram-devshm)
8. [Verify Metrics Before Training](#8-verify-metrics-before-training)
9. [Run Training](#9-run-training)
   - [9e. Recommended: Train First, Evaluate Separately (avoids OOM)](#9e-recommended-train-first-evaluate-separately)
10. [Fine-Tuning Strategies](#10-fine-tuning-strategies)
11. [OFA-Specific Notes](#11-ofa-specific-notes)
12. [All CLI Arguments Reference](#12-all-cli-arguments-reference)
13. [Evaluation Metrics](#13-evaluation-metrics)
14. [Output Files](#14-output-files)
15. [Resuming Training](#15-resuming-training)
16. [Troubleshooting](#16-troubleshooting)

---

## 1. Project Structure

```
dataset/                                  ← working directory (run everything from here)
├── train_ofa_h5.py                       ← main OFA training script
├── train_blip_h5.py                      ← BLIP training script (separate)
├── requirements.txt                      ← Python dependencies
├── fashiongen_256_256_train.h5           ← training set (~10 GB)
├── fashiongen_256_256_validation.h5      ← validation set
├── OFA/                                  ← cloned OFA repo (custom transformers fork)
│   └── transformers/                     ← installed via: pip install OFA/transformers/
├── offline_models/                       ← pre-downloaded models (no internet needed)
│   ├── ofa-base/                         ← OFA weights + tokenizer
│   ├── roberta-large/                    ← BERTScore backbone
│   ├── clip-vit-base-patch32/            ← CLIPScore (HF CLIP)
│   └── open_clip_ViT-B-32.bin           ← CLIPScore (open_clip weights)
│   [spice_lib/ not created — SPICE disabled, Stanford CoreNLP unreachable]
└── ofa-base_FullFineTune_TIMESTAMP/      ← output dir (auto-created per run)
    ├── ckpt_epoch1.pt
    ├── ckpt_epoch2.pt
    └── metrics.json
```

> **Key rule:** Compute nodes on this cluster have **no internet access**.
> Everything needed for training must be downloaded on the head node first.

---

## 2. Connect to the Cluster

Login with your University User Number (UUN):

```bash
ssh UUN@mlp.inf.ed.ac.uk
```

You land on the **head node** (e.g., `hastings`). Navigate to your project and activate your environment:

```bash
cd /path/to/your/project/dataset/
conda activate mls          # or: source activate mls
```

> All download and install steps (Sections 3–4) must be done on the head node.
> Only Sections 6–8 are run on the compute node.

---

## 3. Install Dependencies (Head Node)

### 3a. PyTorch with CUDA 11.8 (matches A40 / A6000 driver)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3b. Install the OFA custom transformers fork (CRITICAL)

Standard `pip install transformers` does **not** include OFA support.
You must install the OFA-specific fork:

```bash
git clone --single-branch --branch feature/add_transformers \
    https://github.com/OFA-Sys/OFA.git
pip install OFA/transformers/
```

This installs OFATokenizer and OFAForConditionalGeneration. Do this **before**
any other `transformers` install or after any `pip install transformers` call,
as it will overwrite the standard version.

### 3c. Core dependencies

```bash
pip install numpy h5py Pillow tqdm accelerate huggingface_hub \
            pycocotools pycocoevalcap bert-score torchmetrics open_clip_torch
```

### 3d. LoRA support (optional — required for `--use_lora` strategy)

```bash
pip install peft
```

### 3e. Optional but recommended

```bash
# Faster JPEG decoding (AVX2-accelerated — significant speedup on cluster CPUs)
pip install pillow-simd
```

> **SPICE is disabled.** Stanford CoreNLP servers are unreachable from the cluster.
> All other metrics (BLEU / METEOR / ROUGE_L / CIDEr / BERTScore / CLIPScore) work
> fully offline without Java.

### 3f. Full requirements for reference

```
torch
torchvision
numpy
h5py
Pillow
tqdm
# OFA custom transformers fork installed from local clone (see 3b above)
accelerate
huggingface_hub
pycocotools
pycocoevalcap
bert-score
torchmetrics
open_clip_torch
peft            # for LoRA
```

---

## 4. Prepare Offline Assets (Head Node)

The compute nodes are offline. All model weights must be downloaded on the head
node before submitting a job.

### 4a. Download all models in one command

```bash
python train_ofa_h5.py \
    --download_models \
    --offline_models_dir ./offline_models \
    --model_name OFA-Sys/ofa-base
```

This downloads and saves:

| Folder / File                           | Purpose                           | Size (approx) |
|-----------------------------------------|-----------------------------------|---------------|
| `offline_models/ofa-base/`             | OFA weights + tokenizer           | ~720 MB       |
| `offline_models/roberta-large/`         | BERTScore backbone                | ~1.4 GB       |
| `offline_models/clip-vit-base-patch32/` | CLIPScore (HF CLIP)               | ~600 MB       |
| `offline_models/open_clip_ViT-B-32.bin` | CLIPScore (open_clip)             | ~350 MB       |

**Download fallback:** If the OFA fork is installed, the script uses
`OFAForConditionalGeneration.save_pretrained()` (preferred). If the fork is
NOT installed (e.g., on a machine where you only want to cache weights),
it falls back to `huggingface_hub.snapshot_download()` — the raw weight files
are saved, but the fork is still required at training time to instantiate the
model class.

> If `offline_models/` already contains these folders,
> the script skips any already-downloaded item automatically.

### 4b. Verify the offline_models directory

```bash
ls -lh offline_models/
```

Expected output:

```
drwxr-xr-x  clip-vit-base-patch32/
drwxr-xr-x  ofa-base/
-rw-r--r--  open_clip_ViT-B-32.bin
drwxr-xr-x  roberta-large/
```

### 4c. Force offline mode at training time

Set these environment variables on the compute node before training:

```bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

---

## 5. Check Available Resources

Run these on the **head node** to find nodes with free GPUs and CPUs before
requesting an allocation.

### Check available GPUs (partition ICF-Free)

```bash
sinfo -p ICF-Free -N -o "%.10N %.6D %.15C %.10m %.25f %.10G"
```

**Column guide:**

| Column | Meaning                                              |
|--------|------------------------------------------------------|
| `%N`   | Node name (e.g., `crannog06`)                        |
| `%D`   | Number of nodes                                      |
| `%C`   | CPUs: `allocated/idle/other/total`                   |
| `%m`   | Memory (MB)                                          |
| `%f`   | Features / GPU model name                            |
| `%G`   | GPU resources (e.g., `gpu:a40:4`)                   |

### Check available CPUs (partition ICF-Free)

```bash
sinfo -p ICF-Free -N -o "%.10N %.15C"
```

### Check Teaching partition (A6000 GPUs)

```bash
sinfo -p Teaching -N -o "%.10N %.6D %.15C %.10m %.25f %.10G"
```

---

## 6. Allocate a Compute Node

### Option A — ICF-Free partition (recommended, A40 GPUs)

```bash
# 3x A40 GPUs, 48 CPUs (adjust counts to what is available)
srun -p ICF-Free -w crannog06 --gres=gpu:a40:3 --cpus-per-task=48 --pty bash
```

### Option B — Teaching partition (A6000 GPUs)

```bash
# 2x RTX A6000, 8 CPUs
srun -p Teaching --gres=gpu:nvidia_rtx_a6000:2 --cpus-per-task=8 --pty bash
```

> Your shell prompt changes from `[hastings]` to `[crannog06]`.
> Everything from this point runs on the compute node.

After allocation, navigate back to your project and reactivate your environment:

```bash
cd /path/to/your/project/dataset/
conda activate mls
```

---

## 7. Copy Dataset to RAM (`/dev/shm`)

> **This is the single most important performance step.**
> Reading HDF5 files over NFS (network filesystem) is 10–50× slower than
> reading from local RAM. `/dev/shm` is a RAM-backed filesystem.

```bash
echo "Checking available RAM in /dev/shm ..."
df -h /dev/shm

echo "Copying training set to RAM ..."
cp fashiongen_256_256_train.h5 /dev/shm/train.h5

echo "Copying validation set to RAM ..."
cp fashiongen_256_256_validation.h5 /dev/shm/val.h5

echo "Done. Current /dev/shm usage:"
df -h /dev/shm
```

> Typical copy time: 30–90 seconds per file.
> Typical size: ~10–12 GB per file. Make sure the node has at least 25 GB free in `/dev/shm`.

---

## 8. Verify Metrics Before Training

> **Run this once on the compute node after copying data to `/dev/shm`.**
> Confirms every metric tool is working in the offline environment.

This mode skips training entirely. It:
1. Loads the OFA model from `offline_models/`
2. Generates captions for a small slice of the validation set (default: 64 samples)
3. Runs the full metric pipeline (BLEU / METEOR / ROUGE_L / CIDEr / BERTScore / CLIPScore)
4. Prints a `[PASS]` / `[FAIL]` report for every metric
5. Saves `metrics_check.json` with all values
6. Exits with code `0` (all pass) or `1` (any hard failure)

**SPICE is disabled** and does not appear in the report.

### The command

```bash
python train_ofa_h5.py \
  --check_metrics \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models
```

To test a larger sample:

```bash
python train_ofa_h5.py \
  --check_metrics \
  --check_n_samples 200 \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models
```

### Example output

```
=================================================================
METRICS CHECK REPORT
=================================================================
  Status  Metric                Value / Note
  ------------------------------------------------------------
  [PASS]  BLEU_1                0.3715
  [PASS]  BLEU_2                0.2551
  [PASS]  BLEU_3                0.1812
  [PASS]  BLEU_4                0.1289
  [PASS]  METEOR                0.2384
  [PASS]  ROUGE_L               0.3441
  [PASS]  CIDEr                 0.9562
  [PASS]  BERTScore_P           0.8698
  [PASS]  BERTScore_R           0.8587
  [PASS]  BERTScore_F1          0.8641
  [PASS]  CLIPScore             67.8200
  ------------------------------------------------------------
  OVERALL: PASS
=================================================================
```

---

## 9. Run Training

### 9a. Set offline environment variables

```bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### 9b. Full Fine-Tuning (default — best metrics)

Trains all OFA parameters (encoder + decoder) end-to-end.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 14 \
  --lr 1e-5 \
  --grad_accum 4
```

### 9c. FrozenEncoder (`--freeze_encoder` — lower VRAM)

Freezes the OFA encoder; only the decoder is updated. Reduces VRAM by ~40%.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --freeze_encoder \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 14 \
  --lr 1e-5 \
  --grad_accum 4
```

### 9d. LoRA Fine-Tuning (`--use_lora` — minimal VRAM, fast)

Adds small low-rank adapters (~1–5% trainable params). Best when VRAM is very
tight or you want rapid iteration. Requires `pip install peft`.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --use_lora \
  --lora_r 16 \
  --lora_alpha 32 \
  --epochs 5 \
  --batch_size 16 \
  --num_workers 14 \
  --lr 1e-5 \
  --grad_accum 4
```

### 9e. Recommended: Train First, Evaluate Separately

> **OOM during evaluation?** This is the recommended fix.
>
> When running with multiple GPUs, all ranks hold the OFA model in memory during
> caption generation. After generation, rank 0 additionally loads BERTScore
> (~1.4 GB) and CLIPScore (~600 MB) on top of the OFA model. This can exceed
> available VRAM or system RAM.
>
> **The solution is to separate training and evaluation into two jobs.**

#### Step 1 — Train without evaluation

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 14 \
  --lr 1e-5 \
  --grad_accum 4 \
  --train_only
```

Output after 5 epochs:

```
ofa-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt
├── ckpt_epoch2.pt
├── ckpt_epoch3.pt
├── ckpt_epoch4.pt
├── ckpt_epoch5.pt
└── metrics.json    ← train_loss per epoch, eval_skipped: true
```

#### Step 2 — Evaluate a checkpoint (single process, no torchrun)

```bash
python train_ofa_h5.py \
  --eval_only \
  --checkpoint ./ofa-base_FullFineTune_20260219_143022/ckpt_epoch5.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --batch_size 8 \
  --num_workers 8
```

Output: `eval_epoch5.json` saved in the same directory as `ckpt_epoch5.pt`.

---

## 10. Fine-Tuning Strategies

### Strategy 1 — Full Fine-Tuning (default, recommended)

```
OFA Encoder  ──►  [trainable]
OFA Decoder  ──►  [trainable]
```

- **When to use:** When you want the highest possible metric scores.
- **VRAM:** Highest.
- **Recommended settings:** `lr=1e-5`, `label_smoothing=0.1`, `grad_accum=4`, 5 epochs.
- **CLI:** No extra flag needed.

### Strategy 2 — FrozenEncoder (`--freeze_encoder`)

```
OFA Encoder  ──►  [FROZEN — weights unchanged]
OFA Decoder  ──►  [trainable]
```

- **When to use:** When VRAM is tight. The OFA encoder generalises well to fashion
  images from its large pre-training, so freezing it loses relatively little.
- **Note:** The frozen encoder is kept in `.eval()` mode to prevent batch norm
  running statistics from being updated.
- **CLI:** Add `--freeze_encoder`.

### Strategy 3 — LoRA (`--use_lora`)

```
OFA Encoder  ──►  [frozen base + small trainable LoRA adapters]
OFA Decoder  ──►  [frozen base + small trainable LoRA adapters]
```

- **When to use:** When VRAM is very limited, or for rapid iteration without
  fully fine-tuning all parameters.
- **Trainable params:** ~1–5% of total.
- **LoRA targets:** `q_proj`, `v_proj`, `k_proj`, `out_proj` (OFA attention layers).
- **Can increase batch size:** Because most parameters are frozen, VRAM drops
  significantly; increase `--batch_size` to compensate.
- **CLI:** Add `--use_lora`. Tune with `--lora_r`, `--lora_alpha`, `--lora_dropout`.

### Strategy comparison

| Property               | Full Fine-Tune    | FrozenEncoder      | LoRA               |
|------------------------|-------------------|--------------------|--------------------|
| Encoder                | Trainable         | Frozen             | Frozen + adapters  |
| Decoder                | Trainable         | Trainable          | Frozen + adapters  |
| Trainable params       | ~100%             | ~50%               | ~1–5%              |
| VRAM                   | Highest           | Medium             | Lowest             |
| Speed                  | Baseline          | ~15% faster        | ~30% faster        |
| Expected metrics       | Best              | ~1–3% below full   | ~3–8% below full   |
| CLI flag               | *(none)*          | `--freeze_encoder` | `--use_lora`       |
| Output dir suffix      | `_FullFineTune_`  | `_FrozenEncoder_`  | `_LoRA_`           |
| Requires `peft`        | No                | No                 | Yes                |

---

## 11. OFA-Specific Notes

### Why OFA needs a custom transformers fork

OFA was developed using Fairseq (Meta's framework), then wrapped with a
HuggingFace-compatible interface. However, this interface was never merged into
the main `transformers` repository. The OFA team maintains their own fork at
`github.com/OFA-Sys/OFA`, branch `feature/add_transformers`.

### Image normalization

OFA uses **different normalization from ImageNet**:

```
mean = [0.5, 0.5, 0.5]
std  = [0.5, 0.5, 0.5]
```

Every official OFA example uses these values. The script applies them
automatically — do not add `--resize` with ImageNet presets.

### Image resolution by model size

| Model          | Input resolution |
|----------------|-----------------|
| `ofa-tiny`     | 256 × 256       |
| `ofa-medium`   | 256 × 256       |
| `ofa-base`     | 384 × 384       |
| `ofa-large`    | 480 × 480       |
| `ofa-huge`     | 480 × 480       |

The script auto-detects the correct resolution from `--model_name`. You can
override with `--resize N`.

### OFA captioning prompt

OFA uses a text query to steer generation. The default is:

```
" what does the image describe?"
```

Note the leading space — this is intentional (from the official OFA examples).
Override with `--ofa_prompt`.

### Loss computation with label smoothing

The OFA HF fork's internal loss does not apply label smoothing. The script
computes cross-entropy manually with `label_smoothing=0.1`, which is the
official OFA training default. This is handled transparently — you do not
need to change anything.

### decoder_input_ids — do NOT pass manually

The OFA fork creates `decoder_input_ids` internally by right-shifting labels.
Passing them explicitly causes a double-shift and produces garbage outputs.
The script handles this correctly.

### patch_masks

`patch_masks` is required for OFA's `forward()` (all-True for standard
captioning). It is NOT passed to `model.generate()`, which handles masking
internally. The script handles both cases correctly.

---

## 12. All CLI Arguments Reference

### Offline Models

| Argument | Default | Description |
|----------|---------|-------------|
| `--download_models` | `False` | Download all models to `--offline_models_dir` and exit. Run on head node with internet. |
| `--offline_models_dir` | `./offline_models` | Directory containing pre-downloaded OFA, BERTScore, CLIP assets. |

### Data

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_h5` | *(required for training)* | Path to training HDF5. Use `/dev/shm/train.h5` after copying to RAM. |
| `--val_h5` | *(required for training / eval)* | Path to validation HDF5. |
| `--image_key` | *(auto-detect)* | HDF5 key for the image dataset. |
| `--caption_keys` | 6 default columns | HDF5 column names to concatenate as caption. Default: `input_category input_subcategory input_gender input_department input_composition input_description`. |
| `--h5_in_memory` | `False` | Load entire HDF5 into RAM before training. |
| `--max_train_items` | *(all)* | Cap training set size (smoke-test). |
| `--max_val_items` | *(all)* | Cap validation set size. |

### Model

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `OFA-Sys/ofa-base` | OFA model ID: `OFA-Sys/ofa-{tiny,medium,base,large,huge}`. |
| `--resume_from` | *(none)* | Path to a `.pt` checkpoint to resume from. |

### Fine-Tuning Strategy

| Argument | Default | Description |
|----------|---------|-------------|
| `--use_lora` | `False` | LoRA: add small trainable adapters, freeze base weights. `pip install peft` required. |
| `--freeze_encoder` | `False` | FrozenEncoder: freeze the OFA encoder, train only the decoder. |

### LoRA Configuration

| Argument | Default | Description |
|----------|---------|-------------|
| `--lora_r` | `16` | LoRA rank (adapter bottleneck dimension). |
| `--lora_alpha` | `32` | LoRA alpha (scaling factor; effective lr scale = alpha/r). |
| `--lora_dropout` | `0.1` | Dropout applied inside LoRA layers. |
| `--lora_target_modules` | `q_proj v_proj k_proj out_proj` | Attention modules to apply LoRA to. |
| `--lora_bias` | `none` | Bias training mode: `none`, `all`, or `lora_only`. |

### Training Hyperparameters

| Argument | Default | Recommended | Description |
|----------|---------|-------------|-------------|
| `--epochs` | `5` | `5` | Training epochs. Official OFA Stage-1 uses 5 epochs. |
| `--batch_size` | `8` | `8` | Per-GPU batch size. Official OFA uses 8 per GPU with 4 grad_accum. |
| `--num_workers` | `8` | `CPUs ÷ GPUs − 2` | DataLoader workers per GPU. With 48 CPUs across 3 GPUs: `--num_workers 14`. |
| `--lr` | `1e-5` | `1e-5` | AdamW learning rate. Official OFA Stage-1 recommendation. |
| `--weight_decay` | `0.01` | `0.01` | AdamW weight decay. |
| `--warmup_ratio` | `0.06` | `0.06` | Fraction of total steps used for warmup. Official OFA: 0.06. |
| `--grad_accum` | `4` | `4` | Gradient accumulation. Official OFA uses 4 (effective batch = 8 × GPUs × 4). |
| `--max_grad_norm` | `1.0` | `1.0` | Gradient clipping norm. |
| `--max_text_len` | `64` | `64` | Maximum tokenised caption length. |
| `--resize` | *(auto)* | *(auto)* | Image resolution. Auto-detected from model size if omitted. |
| `--label_smoothing` | `0.1` | `0.1` | Label smoothing. Official OFA uses 0.1. |

### OFA-Specific

| Argument | Default | Description |
|----------|---------|-------------|
| `--ofa_prompt` | `" what does the image describe?"` | OFA captioning prompt. Note the leading space — this is intentional. |

### Generation (for evaluation)

| Argument | Default | Description |
|----------|---------|-------------|
| `--gen_max_new_tokens` | `64` | Maximum tokens generated per caption during evaluation. |
| `--gen_num_beams` | `4` | Beam search width. Higher = better quality but slower. |
| `--gen_no_repeat_ngram_size` | `3` | Prevents the model from repeating n-grams of this size. |

### Misc

| Argument | Default | Description |
|----------|---------|-------------|
| `--seed` | `42` | Random seed. |
| `--use_compile` | `False` | Enable `torch.compile` (PyTorch 2.0+). |
| `--no_amp` | `False` | Disable bfloat16 mixed precision. |
| `--log_every` | `20` | Log loss every N optimizer steps. |

### Metrics Check

| Argument | Default | Description |
|----------|---------|-------------|
| `--check_metrics` | `False` | Run offline metrics check instead of training. Only `--val_h5` required. |
| `--check_n_samples` | `64` | Number of val samples for `--check_metrics`. |

### Train-Only / Eval-Only Modes

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_only` | `False` | Train without evaluation. Only `--train_h5` required. |
| `--eval_only` | `False` | Skip training; evaluate a checkpoint. Requires `--checkpoint` and `--val_h5`. |
| `--checkpoint` | *(none)* | Path to `.pt` checkpoint for `--eval_only`. |

---

## 13. Evaluation Metrics

All metrics are computed on the full validation set after every epoch (or via
`--eval_only`). **All active metrics run fully offline.**

| Metric | Tool | Notes |
|--------|------|-------|
| **BLEU-1 / BLEU-2 / BLEU-3 / BLEU-4** | `pycocoevalcap` | n-gram precision. BLEU-4 is the primary n-gram metric. |
| **METEOR** | `pycocoevalcap` | Harmonic mean of precision/recall with synonym matching. |
| **ROUGE_L** | `pycocoevalcap` | Longest common subsequence recall. |
| **CIDEr** | `pycocoevalcap` | Consensus-based metric; best correlates with human judgement for image captioning. |
| **SPICE** | *(disabled)* | Stanford CoreNLP servers unreachable. Removed from report. |
| **BERTScore P / R / F1** | `bert-score` | Semantic similarity using `roberta-large`. F1 is the primary figure. |
| **CLIPScore** | `torchmetrics` or `open_clip` | Image-text alignment (0–100). Higher is better. |

---

## 14. Output Files

### Standard training run (with evaluation)

```
ofa-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt
├── ckpt_epoch2.pt
├── ckpt_epoch3.pt
├── ckpt_epoch4.pt
├── ckpt_epoch5.pt
└── metrics.json
```

For LoRA runs the directory name uses `_LoRA_`; for FrozenEncoder, `_FrozenEncoder_`.

### Train-only run (`--train_only`)

```
ofa-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt
├── ...
├── ckpt_epoch5.pt
├── metrics.json         ← train_loss per epoch, eval_skipped: true
├── eval_epoch1.json     ← produced later by --eval_only
└── eval_epoch5.json
```

### Example `metrics.json` — standard run

```json
{
  "model_name": "OFA-Sys/ofa-base",
  "fine_tuning_strategy": "FullFineTune",
  "epochs": {
    "epoch_1": {
      "train_loss": 3.1204,
      "train_time_sec": 2104.3,
      "eval_time_sec": 285.1,
      "peak_vram_gb": 20.1,
      "metrics": {
        "num_samples": 5070,
        "BLEU_1": 0.398,
        "BLEU_2": 0.278,
        "BLEU_3": 0.198,
        "BLEU_4": 0.141,
        "METEOR": 0.252,
        "ROUGE_L": 0.371,
        "CIDEr": 0.988,
        "BERTScore_P": 0.869,
        "BERTScore_R": 0.858,
        "BERTScore_F1": 0.863,
        "CLIPScore": 69.81
      }
    }
  }
}
```

### Example `eval_epochN.json` — produced by `--eval_only`

```json
{
  "checkpoint": "/path/to/ckpt_epoch5.pt",
  "epoch": 5,
  "strategy": "FullFineTune",
  "freeze_encoder": false,
  "use_lora": false,
  "val_h5": "/dev/shm/val.h5",
  "timestamp": "20260219_171800",
  "gen_time_sec": 380.2,
  "metric_time_sec": 52.1,
  "metrics": {
    "num_samples": 5070,
    "BLEU_4": 0.158,
    "CIDEr": 1.042,
    "BERTScore_F1": 0.869,
    "CLIPScore": 72.10
  }
}
```

---

## 15. Resuming Training

If a job is interrupted, resume from the last saved checkpoint:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --epochs 5 \
  --batch_size 8 \
  --num_workers 14 \
  --resume_from ./ofa-base_FullFineTune_20260219_143022/ckpt_epoch3.pt
```

The script restores model weights, optimizer state, and scheduler state, then
continues from epoch 4. A strategy mismatch between the checkpoint and current
flags prints a warning rather than crashing.

---

## 16. Troubleshooting

### `ImportError: cannot import name 'OFAForConditionalGeneration'`

The OFA custom transformers fork is not installed.

```bash
git clone --single-branch --branch feature/add_transformers \
    https://github.com/OFA-Sys/OFA.git
pip install OFA/transformers/
```

If you already have the fork installed but it was overwritten by a later
`pip install transformers`, reinstall the fork:

```bash
pip install OFA/transformers/ --force-reinstall
```

### Out of Memory (OOM)

#### During evaluation (most common)

All DDP ranks hold the OFA model during generation. Rank 0 then loads BERTScore
(~1.4 GB) and CLIPScore (~600 MB) on top.

**Recommended fix:**

```bash
# Step 1: train without evaluation
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --epochs 5 --batch_size 8 --num_workers 14 --lr 1e-5 --grad_accum 4 \
  --train_only

# Step 2: evaluate each checkpoint (single process, one GPU)
python train_ofa_h5.py \
  --eval_only \
  --checkpoint ./ofa-base_FullFineTune_.../ckpt_epoch5.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --batch_size 8 --num_workers 8
```

#### During training

```bash
# Reduce batch size and increase grad_accum to keep effective batch the same
--batch_size 4 --grad_accum 8

# Switch to LoRA (fewest trainable params, lowest VRAM)
--use_lora

# Switch to FrozenEncoder (~40% lower VRAM than full fine-tuning)
--freeze_encoder
```

### OFA model generates empty or repetitive outputs

Common causes and fixes:

1. **Wrong normalization** — the script uses `mean=std=[0.5,0.5,0.5]` (OFA standard).
   If you see blank outputs, verify you have not overridden `--resize` to an
   incompatible value.

2. **Prompt format** — the OFA captioning prompt needs a leading space:
   `" what does the image describe?"`. Check `--ofa_prompt`.

3. **`no_repeat_ngram_size` too high** — for short captions this can suppress
   all valid tokens. Reduce with `--gen_no_repeat_ngram_size 0` to disable it.

4. **Learning rate too high** — if `lr > 1e-4`, OFA training can diverge.
   Stick to the recommended `1e-5`.

### Training is slow / HDF5 bottleneck

Verify you copied the dataset to `/dev/shm`:

```bash
ls -lh /dev/shm/
df -h /dev/shm
```

### SPICE (disabled)

SPICE is **disabled** — Stanford CoreNLP servers are unreachable from the cluster.
SPICE does not appear in the `--check_metrics` report or in `metrics.json`.

### `TRANSFORMERS_OFFLINE=1` but model still fails to load

The OFA model was not fully saved to `offline_models/ofa-base/`. Re-run
`--download_models` on the head node (with the OFA fork installed) and verify
`offline_models/ofa-base/` contains `config.json`, `pytorch_model.bin`,
`vocab.json`, and `merges.txt`.

### DataLoader workers crash

```bash
--num_workers 4
# or to disable multiprocessing entirely:
--num_workers 0
```

### DDP NCCL timeout

Ensure `--nproc-per-node` exactly matches the number of GPUs requested with `--gres`.

---

## Quick-Reference: Common Commands

```bash
# ── HEAD NODE ──────────────────────────────────────────────────────────────

# Install OFA custom transformers fork (REQUIRED, one-time)
git clone --single-branch --branch feature/add_transformers \
    https://github.com/OFA-Sys/OFA.git
pip install OFA/transformers/

# Check GPU availability (ICF-Free partition)
sinfo -p ICF-Free -N -o "%.10N %.6D %.15C %.10m %.25f %.10G"

# Download all offline assets (first time only)
python train_ofa_h5.py --download_models --offline_models_dir ./offline_models \
    --model_name OFA-Sys/ofa-base

# ── COMPUTE NODE (after srun) ──────────────────────────────────────────────

# Allocate 3x A40, 48 CPUs
srun -p ICF-Free -w crannog06 --gres=gpu:a40:3 --cpus-per-task=48 --pty bash

# Copy dataset to RAM
cp fashiongen_256_256_train.h5      /dev/shm/train.h5
cp fashiongen_256_256_validation.h5 /dev/shm/val.h5

# Set offline mode
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Verify all metrics work before training (single process)
python train_ofa_h5.py \
  --check_metrics \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models

# ── RECOMMENDED: TRAIN FIRST, EVALUATE SEPARATELY ──────────────────────────

# Step 1 — Full fine-tuning, no evaluation
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --epochs 5 --batch_size 8 --num_workers 14 --lr 1e-5 --grad_accum 4 \
  --train_only

# Step 2 — Evaluate a checkpoint (single process, no torchrun)
python train_ofa_h5.py \
  --eval_only \
  --checkpoint ./ofa-base_FullFineTune_20260219_143022/ckpt_epoch5.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --batch_size 8 --num_workers 8
# → saves eval_epoch5.json next to the checkpoint

# ── STRATEGY VARIANTS ───────────────────────────────────────────────────────

# LoRA fine-tuning (lowest VRAM)
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --use_lora --lora_r 16 --lora_alpha 32 \
  --epochs 5 --batch_size 16 --num_workers 14 --lr 1e-5 --grad_accum 4

# FrozenEncoder fine-tuning (medium VRAM)
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_ofa_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --freeze_encoder \
  --epochs 5 --batch_size 8 --num_workers 14 --lr 1e-5 --grad_accum 4
```
