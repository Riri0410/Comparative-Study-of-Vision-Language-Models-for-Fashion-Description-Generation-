# BLIP Fine-Tuning on FashionGen — Complete Cluster Guide

> **Model:** BLIP (`Salesforce/blip-image-captioning-base`) — image captioning for fashion.
> **Task:** Generate structured fashion captions from FashionGen HDF5 data.
> **Cluster:** MLP / Edinburgh Informatics (`mlp.inf.ed.ac.uk`), partition `ICF-Free`.

---

## Quick Start — Copy-Paste Commands

> Assumes you have already run the one-time setup (Sections 3–7).
> All commands run from the compute node in the `dataset/` directory with `conda activate mls`.

```bash
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

### Mode 1 — Train only (no evaluation, saves checkpoints each epoch)
> Use this when you want to train fast without the memory cost of evaluation.
> Evaluate separately afterwards with Mode 2.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 4 \
  --lr 5e-5 \
  --grad_accum 4 \
  --train_only
```

Add `--freeze_encoder` to freeze the ViT and train only the decoder (faster, lower VRAM).

---

### Mode 2 — Evaluate a saved checkpoint (single process, no torchrun)
> Run this after Mode 1 for each epoch checkpoint you want to score.
> Saves `eval_epochN.json` next to the checkpoint file.

```bash
python train_blip_h5.py \
  --eval_only \
  --checkpoint ./blip-image-captioning-base_FullFineTune_TIMESTAMP/ckpt_epoch3.pt \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --batch_size 64 \
  --num_workers 4
```

---

### Mode 3 — Train + evaluate together (use only if no OOM)
> Runs evaluation after every epoch. Requires both `--train_h5` and `--val_h5`.
> If this causes OOM, use Mode 1 + Mode 2 instead.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 4 \
  --lr 5e-5 \
  --grad_accum 4
```

---

### Mode 4 — Check all metrics work before training (< 3 min)
> Generates captions for 64 val samples and runs all metrics.
> Prints `[PASS]` / `[FAIL]` for each metric. Run once after arriving on the compute node.

```bash
python train_blip_h5.py \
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
11. [All CLI Arguments Reference](#11-all-cli-arguments-reference)
12. [Evaluation Metrics](#12-evaluation-metrics)
13. [Output Files](#13-output-files)
14. [Resuming Training](#14-resuming-training)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. Project Structure

```
dataset/                                  ← working directory (run everything from here)
├── train_blip_h5.py                      ← main training script
├── requirements.txt                      ← Python dependencies
├── fashiongen_256_256_train.h5           ← training set (~10 GB)
├── fashiongen_256_256_validation.h5      ← validation set
├── offline_models/                       ← pre-downloaded models (no internet needed)
│   ├── blip-image-captioning-base/       ← BLIP weights + processor
│   ├── roberta-large/                    ← BERTScore backbone
│   ├── clip-vit-base-patch32/            ← CLIPScore (HF CLIP)
│   └── open_clip_ViT-B-32.bin            ← CLIPScore (open_clip weights)
│   [spice_lib/ not created — SPICE disabled, Stanford CoreNLP unreachable]
├── artifacts/                            ← checkpoints saved here (auto-created)
└── runs/                                 ← metrics JSON logs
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

### 3b. Core dependencies

```bash
pip install numpy h5py Pillow tqdm transformers accelerate huggingface_hub \
            pycocotools pycocoevalcap bert-score torchmetrics open_clip_torch
```

### 3c. Optional but recommended

```bash
# Faster JPEG decoding (AVX2-accelerated — significant speedup on cluster CPUs)
pip install pillow-simd
```

> **SPICE is disabled.** Stanford CoreNLP servers are unreachable from the cluster.
> Java and SPICE code are preserved as comments in `train_blip_h5.py` for future use.
> All other metrics (BLEU / METEOR / ROUGE_L / CIDEr / BERTScore / CLIPScore) work
> fully offline without Java.

### 3d. Full requirements.txt for reference

```
torch
torchvision
numpy
h5py
Pillow
tqdm
transformers
accelerate
huggingface_hub
pycocotools
pycocoevalcap
bert-score
torchmetrics
open_clip_torch
```

---

## 4. Prepare Offline Assets (Head Node)

The compute nodes are offline. All model weights must be downloaded on the head
node before submitting a job.

> **SPICE is disabled.** Stanford CoreNLP servers are unreachable from the cluster.
> The SPICE JAR download step (step 5) has been commented out of `--download_models`.
> All SPICE code is preserved in `train_blip_h5.py` as comments tagged `# [SPICE]`
> and can be re-enabled if server access is restored.

### 4a. Download all models in one command

```bash
python train_blip_h5.py \
    --download_models \
    --offline_models_dir ./offline_models \
    --model_name Salesforce/blip-image-captioning-base
```

This downloads and saves:

| Folder / File                           | Purpose                           | Size (approx) |
|-----------------------------------------|-----------------------------------|---------------|
| `offline_models/blip-image-captioning-base/` | BLIP model + processor      | ~990 MB       |
| `offline_models/roberta-large/`         | BERTScore backbone                | ~1.4 GB       |
| `offline_models/clip-vit-base-patch32/` | CLIPScore (HF CLIP)               | ~600 MB       |
| `offline_models/open_clip_ViT-B-32.bin` | CLIPScore (open_clip)             | ~350 MB       |

> If `offline_models/` already contains these folders,
> the script skips any already-downloaded item automatically.

### 4b. Verify the offline_models directory

```bash
ls -lh offline_models/
```

Expected output:

```
drwxr-xr-x  blip-image-captioning-base/
drwxr-xr-x  clip-vit-base-patch32/
-rw-r--r--  open_clip_ViT-B-32.bin
drwxr-xr-x  roberta-large/
```

> `spice_lib/` is **not** created — SPICE is disabled (Stanford CoreNLP unreachable).
> The `spice_lib/` subfolder name constant and all SPICE code are preserved in the
> script as comments tagged `# [SPICE]`.

### 4c. Force offline mode at training time

Set these environment variables on the compute node before training so that
`transformers` and `datasets` do not try to connect to the internet:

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

Look for nodes where the GPU count in `%G` is higher than the allocated count.

### Check available CPUs (partition ICF-Free)

```bash
sinfo -p ICF-Free -N -o "%.10N %.15C"
```

The CPU field format is `allocated/idle/other/total`.
A node showing `0/48/0/48` has all 48 CPUs idle.

### Check Teaching partition (A6000 GPUs)

```bash
sinfo -p Teaching -N -o "%.10N %.6D %.15C %.10m %.25f %.10G"
```

### Quick summary of all partitions

```bash
sinfo -o "%.12P %.5a %.10l %.6D %.15C %.10m %.25G"
```

---

## 6. Allocate a Compute Node

Once you have identified a node with free resources, request an interactive session.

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

> Your shell prompt changes from `[hastings]` to `[crannog06]` (or whichever node
> was allocated). Everything from this point runs on the compute node.

After allocation, navigate back to your project and reactivate your environment:

```bash
cd /path/to/your/project/dataset/
conda activate mls
```

---

## 7. Copy Dataset to RAM (`/dev/shm`)

> **This is the single most important performance step.**
> Reading HDF5 files over NFS (network filesystem) is 10–50× slower than
> reading from local RAM. `/dev/shm` is a RAM-backed filesystem — copying
> the dataset there before training eliminates all I/O bottlenecks.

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

> Typical copy time: 30–90 seconds per file depending on network speed.
> Typical size: ~10–12 GB per file. Make sure the node has at least 25 GB free in `/dev/shm`.
> To check available RAM before copying: `free -h`

---

## 8. Verify Metrics Before Training

> **Run this once on the compute node after copying data to `/dev/shm`.**
> It takes under 3 minutes and confirms every metric tool is working in the
> offline environment before you commit to a multi-hour training run.

This mode skips training entirely. It:
1. Loads the BLIP model from `offline_models/`
2. Generates captions for a small slice of the validation set (default: 64 samples)
3. Runs the full metric pipeline (BLEU / METEOR / ROUGE_L / CIDEr / BERTScore / CLIPScore)
4. Prints a `[PASS]` / `[FAIL]` report for every metric
5. Saves `metrics_check.json` with all values
6. Exits with code `0` (all pass) or `1` (any hard failure)

**SPICE is disabled** and does not appear in the report (code is preserved as comments).
All other metrics must return a numeric value to receive `[PASS]`.

### The command

```bash
# Only --val_h5 required — no --train_h5 needed
python train_blip_h5.py \
  --check_metrics \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name
```

To test a larger sample (more thorough, slower):

```bash
python train_blip_h5.py \
  --check_metrics \
  --check_n_samples 200 \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name
```

### Example output

```
=================================================================
METRICS CHECK REPORT
=================================================================
  Status  Metric                Value / Note
  ------------------------------------------------------------
  [PASS]  BLEU_1                0.3812
  [PASS]  BLEU_2                0.2647
  [PASS]  BLEU_3                0.1893
  [PASS]  BLEU_4                0.1341
  [PASS]  METEOR                0.2419
  [PASS]  ROUGE_L               0.3502
  [PASS]  CIDEr                 0.9871
  [PASS]  BERTScore_P           0.8721
  [PASS]  BERTScore_R           0.8609
  [PASS]  BERTScore_F1          0.8664
  [PASS]  CLIPScore             68.4130
  ------------------------------------------------------------
  OVERALL: PASS  — every metric is working correctly
=================================================================
  Full results saved to: blip-image-captioning-base_FullFineTune_20260219_143022/metrics_check.json
```

> SPICE is disabled and does not appear in the report.
> A `[FAIL]` on any other metric means a dependency is missing or misconfigured —
> fix it before starting a long training run.

---

## 9. Run Training

### 9a. Set offline environment variables

```bash
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### 9b. Full Fine-Tuning (default — best metrics)

Trains both the ViT encoder and the BERT decoder end-to-end.

> **OOM risk:** Combined training + evaluation in one job can cause OOM on
> multi-GPU runs. If this happens, use `--train_only` for training and
> `--eval_only` afterwards. See **Section 9e**.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 14 \
  --lr 5e-5 \
  --grad_accum 4
```

### 9c. Decoder-Only Fine-Tuning (`--freeze_encoder` — faster, lower VRAM)

Freezes the ViT encoder; only the BERT decoder is updated.
Performs within ~0.006 cosine similarity of full fine-tuning.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --freeze_encoder \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 14 \
  --lr 5e-5 \
  --grad_accum 4
```

### 9d. Flag breakdown for the commands above

| Flag | Value | Why |
|------|-------|-----|
| `--nproc-per-node=3` | 3 | One process per GPU (matches `--gres=gpu:a40:3`) |
| `--train_h5 /dev/shm/train.h5` | RAM path | 10–50× faster I/O than NFS |
| `--val_h5 /dev/shm/val.h5` | RAM path | Same reason |
| `--offline_models_dir ./offline_models` | local dir | No internet needed |
| `--caption_keys input_name` | single column | Override the default 6-column caption |
| `--freeze_encoder` | flag | Decoder-Only strategy (omit for Full Fine-Tuning) |
| `--epochs 3` | 3 | Train for 3 epochs |
| `--batch_size 64` | 64 | Per-GPU batch size (effective = 64 × 3 GPUs × 4 grad_accum = 768) |
| `--num_workers 14` | 14 | Data loading workers (≈ CPUs ÷ GPUs − 2; for 48 CPUs / 3 GPUs) |
| `--lr 5e-5` | 5e-5 | Recommended for both strategies |
| `--grad_accum 4` | 4 | Gradient accumulation steps |

---

### 9e. Recommended: Train First, Evaluate Separately

> **OOM during evaluation?** This is the recommended fix.
>
> When running with multiple GPUs, all ranks participate in caption generation.
> After generation, rank 0 must also load the BERTScore model (roberta-large,
> ~1.4 GB) and CLIPScore model (~600 MB) on top of the BLIP model already in
> memory. With large validation sets and multiple worker processes this can
> cause system RAM or GPU memory to run out.
>
> **The solution is to separate training and evaluation into two jobs.**
> Train first without any evaluation (checkpoints still saved after every epoch),
> then score each checkpoint in a separate single-process run.

#### Step 1 — Train without evaluation

No `--val_h5` needed. Checkpoints are saved after every epoch as normal.
Each epoch entry in `metrics.json` records `"eval_skipped": true`.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 14 \
  --lr 5e-5 \
  --grad_accum 4 \
  --train_only
```

Output after 3 epochs:

```
blip-image-captioning-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt
├── ckpt_epoch2.pt
├── ckpt_epoch3.pt
└── metrics.json    ← train_loss per epoch, eval_skipped: true
```

#### Step 2 — Evaluate a checkpoint (single process, no torchrun)

Run once per checkpoint you want to score. Uses one GPU only — far lower memory
pressure. Saves results **next to the checkpoint**.

```bash
# Score epoch 3
python train_blip_h5.py \
  --eval_only \
  --checkpoint ./blip-image-captioning-base_FullFineTune_20260219_143022/ckpt_epoch3.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --batch_size 64 \
  --num_workers 8
```

Output: `eval_epoch3.json` saved in the same directory as `ckpt_epoch3.pt`.

```json
{
  "checkpoint": "/path/to/ckpt_epoch3.pt",
  "epoch": 3,
  "strategy": "FullFineTune",
  "freeze_encoder": false,
  "val_h5": "/dev/shm/val.h5",
  "timestamp": "20260219_171800",
  "gen_time_sec": 312.4,
  "metric_time_sec": 48.2,
  "metrics": {
    "num_samples": 5070,
    "BLEU_4": 0.148,
    "CIDEr":  1.024,
    "BERTScore_F1": 0.866,
    "CLIPScore": 71.42,
    "..."
  }
}
```

> Repeat the Step 2 command for each epoch checkpoint you want to compare.
> `--batch_size 64` works well for single-GPU evaluation; increase to 128 for
> faster throughput if memory allows.

---

## 10. Fine-Tuning Strategies

### Strategy 1 — Full Fine-Tuning (default)

```
ViT Encoder  ──►  [trainable]
BERT Decoder ──►  [trainable]
```

- **When to use:** When you want the highest possible metric scores.
- **Cost:** Higher VRAM and ~5% slower than Decoder-Only.
- **Recommended settings:** `lr=5e-5`, `grad_accum=4`, 1–3 epochs.
- **CLI:** No extra flag needed (this is the default).

```bash
# Example — Full Fine-Tuning with 2 GPUs
torchrun --standalone --nnodes=1 --nproc-per-node=2 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --epochs 3 --batch_size 64 --lr 5e-5 --grad_accum 4
```

### Strategy 2 — Decoder-Only Fine-Tuning (`--freeze_encoder`)

```
ViT Encoder  ──►  [FROZEN — weights unchanged]
BERT Decoder ──►  [trainable]
```

- **When to use:** When VRAM is tight, or when ViT features already generalise
  well to your visual domain (fashion images are close to the web-image pre-training
  distribution, so freezing ViT loses very little).
- **Cost:** ~5% faster per epoch, meaningful VRAM savings.
- **Note:** `find_unused_parameters=True` is set automatically in DDP.
- **CLI:** Add `--freeze_encoder`.

```bash
# Example — Decoder-Only with 2 GPUs
torchrun --standalone --nnodes=1 --nproc-per-node=2 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --freeze_encoder \
  --epochs 3 --batch_size 64 --lr 5e-5 --grad_accum 4
```

### Side-by-side comparison

| Property                | Full Fine-Tuning   | Decoder-Only        |
|-------------------------|--------------------|---------------------|
| ViT encoder             | Trainable          | Frozen              |
| BERT decoder            | Trainable          | Trainable           |
| Trainable params        | ~100% (~247M)      | ~35% (~86M)         |
| VRAM per GPU            | Higher             | Lower               |
| Speed                   | Baseline           | ~5% faster          |
| CIDEr / SPICE           | Best               | Within ~1–2%        |
| BERTScore F1            | Best               | Within ~0.006       |
| CLI flag                | *(none)*           | `--freeze_encoder`  |
| Output dir suffix       | `_FullFineTune_`   | `_DecoderOnly_`     |

---

## 11. All CLI Arguments Reference

### Offline Models

| Argument | Default | Description |
|----------|---------|-------------|
| `--download_models` | `False` | Download all models to `--offline_models_dir` and exit. Run on head node with internet. |
| `--offline_models_dir` | `./offline_models` | Directory containing pre-downloaded BLIP, BERTScore, CLIP, and SPICE assets. |

### Data

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_h5` | *(required)* | Path to training HDF5 file. Use `/dev/shm/train.h5` after copying to RAM. |
| `--val_h5` | *(required)* | Path to validation HDF5 file. Use `/dev/shm/val.h5`. |
| `--image_key` | *(auto-detect)* | HDF5 key for the image dataset. Auto-detected if omitted. |
| `--caption_keys` | 6 default columns | One or more HDF5 column names to concatenate as the caption. Example: `--caption_keys input_name` or `--caption_keys input_category input_description`. Default columns: `input_category input_subcategory input_gender input_department input_composition input_description`. |
| `--h5_in_memory` | `False` | Load the entire HDF5 file into RAM before training starts. Good when `/dev/shm` copy is not used. |
| `--max_train_items` | *(all)* | Cap the training set size (useful for quick smoke-tests). |
| `--max_val_items` | *(all)* | Cap the validation set size. |

### Model

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `Salesforce/blip-image-captioning-base` | HuggingFace model ID or local path. If `offline_models/blip-image-captioning-base/` exists, used automatically. |
| `--resume_from` | *(none)* | Path to a `.pt` checkpoint to resume training from. |

### Fine-Tuning Strategy

| Argument | Default | Description |
|----------|---------|-------------|
| `--freeze_encoder` | `False` | Enable **Decoder-Only** fine-tuning: freeze ViT encoder, train only BERT decoder. Omit for **Full Fine-Tuning**. |

### Training Hyperparameters

| Argument | Default | Recommended | Description |
|----------|---------|-------------|-------------|
| `--epochs` | `3` | `3` | Number of training epochs. |
| `--batch_size` | `32` | `64` | Per-GPU batch size. Effective batch = `batch_size × num_gpus × grad_accum`. |
| `--num_workers` | `8` | `CPUs ÷ GPUs − 2` | DataLoader worker processes per GPU. With 48 CPUs across 3 GPUs: `--num_workers 14`. |
| `--lr` | `5e-5` | `5e-5` | AdamW learning rate. `5e-5` is the recommended value for both strategies. |
| `--weight_decay` | `0.01` | `0.01` | AdamW weight decay. |
| `--warmup_ratio` | `0.03` | `0.03` | Fraction of total steps used for cosine learning-rate warmup. |
| `--grad_accum` | `4` | `4` | Gradient accumulation steps. Simulates a larger batch without extra VRAM. |
| `--max_grad_norm` | `1.0` | `1.0` | Gradient clipping norm. |
| `--max_text_len` | `64` | `64` | Maximum tokenised caption length (tokens). |
| `--resize` | *(none)* | *(none)* | Resize images to this square size before feeding to BLIP processor. |

### Generation (for evaluation)

| Argument | Default | Description |
|----------|---------|-------------|
| `--gen_max_new_tokens` | `32` | Maximum number of tokens generated per caption during evaluation. |
| `--gen_num_beams` | `3` | Beam search width during caption generation. Higher = better quality but slower. |

### Misc

| Argument | Default | Description |
|----------|---------|-------------|
| `--seed` | `42` | Random seed for reproducibility. |
| `--use_compile` | `False` | Enable `torch.compile` (PyTorch 2.0+). Faster after a slow first-epoch warmup. |
| `--no_amp` | `False` | Disable AMP (bfloat16 mixed precision). Use only if you encounter numerical instability. |
| `--log_every` | `20` | Log loss and throughput every N optimizer steps. |
| `--conditional_prompt` | *(none)* | Optional text prompt prepended to images during BLIP processing (conditional captioning mode). |

### Metrics Check

| Argument | Default | Description |
|----------|---------|-------------|
| `--check_metrics` | `False` | Run the offline metrics check instead of training. Generates captions on `--check_n_samples` val images, runs all metrics, prints PASS/FAIL/SKIP report, saves `metrics_check.json`, exits. Only `--val_h5` required. |
| `--check_n_samples` | `64` | Number of validation samples to generate and score during `--check_metrics`. 64 is fast and sufficient; increase to 200 for a more thorough check. |

### Train-Only / Eval-Only Modes

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_only` | `False` | Train without evaluating after each epoch. Checkpoints are saved normally; `metrics.json` records `"eval_skipped": true` per epoch. Only `--train_h5` required — `--val_h5` is not needed. **Recommended when evaluation causes OOM.** |
| `--eval_only` | `False` | Skip training; load a checkpoint and run full evaluation on `--val_h5`. Saves `eval_epochN.json` in the **same directory as the checkpoint**. Runs single-process (no `torchrun`). Requires `--checkpoint` and `--val_h5`. |
| `--checkpoint` | *(none)* | Path to a `.pt` checkpoint file produced by this script. Required for `--eval_only`. |

---

## 12. Evaluation Metrics

All metrics are computed at the end of every epoch on the full validation set.
**All active metrics run fully offline** — no internet connection is needed.

| Metric | Tool | Notes |
|--------|------|-------|
| **BLEU-1 / BLEU-2 / BLEU-3 / BLEU-4** | `pycocoevalcap` | n-gram precision. BLEU-4 is the primary n-gram metric. |
| **METEOR** | `pycocoevalcap` | Harmonic mean of precision/recall with synonym matching. |
| **ROUGE_L** | `pycocoevalcap` | Longest common subsequence recall. |
| **CIDEr** | `pycocoevalcap` | Consensus-based metric; best correlates with human judgement for image captioning. |
| **SPICE** | *(disabled)* | Stanford CoreNLP servers unreachable. Code preserved as `# [SPICE]` comments in `train_blip_h5.py`. |
| **BERTScore P / R / F1** | `bert-score` | Semantic similarity using `roberta-large` embeddings. F1 is the primary figure. |
| **CLIPScore** | `torchmetrics` or `open_clip` | Image-text alignment score (0–100). Higher is better. |

> To re-enable SPICE: search for `# [SPICE]` in `train_blip_h5.py` and uncomment
> all tagged blocks. Java 1.8+ and network access to Stanford CoreNLP servers will
> be required.

---

## 13. Output Files

### Standard training run (with evaluation)

Each training run creates a timestamped directory:

```
blip-image-captioning-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt       ← model + optimizer + scheduler state (epoch 1)
├── ckpt_epoch2.pt       ← epoch 2 checkpoint
├── ckpt_epoch3.pt       ← epoch 3 checkpoint (latest = best if no early stopping)
└── metrics.json         ← all evaluation metrics per epoch
```

For Decoder-Only runs the directory name uses `_DecoderOnly_` instead.

### Train-only run (`--train_only`)

Same directory structure. `metrics.json` records `eval_skipped: true` instead
of a metrics block. After training finishes, run `--eval_only` on each
checkpoint to produce `eval_epochN.json` files alongside the checkpoints.

```
blip-image-captioning-base_FullFineTune_20260219_143022/
├── ckpt_epoch1.pt
├── ckpt_epoch2.pt
├── ckpt_epoch3.pt
├── metrics.json         ← train_loss per epoch, eval_skipped: true
├── eval_epoch1.json     ← produced by --eval_only (after training)
├── eval_epoch2.json
└── eval_epoch3.json
```

### Example `metrics.json` — standard run (with eval)

```json
{
  "model_name": "Salesforce/blip-image-captioning-base",
  "fine_tuning_strategy": "FullFineTune",
  "freeze_encoder": false,
  "epochs": {
    "epoch_1": {
      "train_loss": 2.4812,
      "train_time_sec": 1820.5,
      "eval_time_sec": 210.3,
      "peak_vram_gb": 18.4,
      "metrics": {
        "num_samples": 5070,
        "BLEU_1": 0.421,
        "BLEU_2": 0.298,
        "BLEU_3": 0.211,
        "BLEU_4": 0.148,
        "METEOR": 0.267,
        "ROUGE_L": 0.389,
        "CIDEr": 1.024,
        "BERTScore_P": 0.872,
        "BERTScore_R": 0.861,
        "BERTScore_F1": 0.866,
        "CLIPScore": 71.42
      }
    }
  }
}
```

> `metrics.json` is written atomically after every epoch via a `.tmp` + `os.replace`
> pattern, so it is never corrupted by a mid-write crash.

### Example `metrics.json` — train-only run (`--train_only`)

```json
{
  "model_name": "Salesforce/blip-image-captioning-base",
  "fine_tuning_strategy": "FullFineTune",
  "freeze_encoder": false,
  "epochs": {
    "epoch_1": {
      "train_loss": 2.4812,
      "train_time_sec": 1820.5,
      "eval_skipped": true
    },
    "epoch_2": {
      "train_loss": 2.1043,
      "train_time_sec": 1815.2,
      "eval_skipped": true
    }
  }
}
```

### Example `eval_epochN.json` — produced by `--eval_only`

```json
{
  "checkpoint": "/path/to/ckpt_epoch3.pt",
  "epoch": 3,
  "strategy": "FullFineTune",
  "freeze_encoder": false,
  "val_h5": "/dev/shm/val.h5",
  "timestamp": "20260219_171800",
  "gen_time_sec": 312.4,
  "metric_time_sec": 48.2,
  "metrics": {
    "num_samples": 5070,
    "BLEU_1": 0.421,
    "BLEU_2": 0.298,
    "BLEU_3": 0.211,
    "BLEU_4": 0.148,
    "METEOR": 0.267,
    "ROUGE_L": 0.389,
    "CIDEr": 1.024,
    "BERTScore_P": 0.872,
    "BERTScore_R": 0.861,
    "BERTScore_F1": 0.866,
    "CLIPScore": 71.42
  }
}
```

---

## 14. Resuming Training

If a job is interrupted, resume from the last saved checkpoint:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --val_h5   /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 \
  --batch_size 64 \
  --num_workers 14 \
  --resume_from ./blip-image-captioning-base_FullFineTune_20260219_143022/ckpt_epoch2.pt
```

The script restores the model weights, optimizer state, and scheduler state,
then continues from epoch 3. A strategy mismatch between checkpoint and current
flags (e.g., checkpoint was `FullFineTune` but `--freeze_encoder` is now set)
will print a warning rather than crash.

---

## 15. Troubleshooting

### Out of Memory (OOM)

#### During evaluation (most common cause)

All DDP ranks hold the BLIP model in memory during caption generation. After
generation, rank 0 additionally loads BERTScore (~1.4 GB) and CLIPScore
(~600 MB). With multiple workers and a large validation set this pushes both
system RAM and GPU VRAM over the limit.

**Recommended fix — train and evaluate in separate jobs:**

```bash
# Step 1: train without evaluation (no --val_h5 needed)
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 --batch_size 64 --num_workers 14 --lr 5e-5 --grad_accum 4 \
  --train_only

# Step 2: evaluate each checkpoint separately (single process, one GPU)
python train_blip_h5.py \
  --eval_only \
  --checkpoint ./blip-..._FullFineTune_.../ckpt_epoch3.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --batch_size 64 --num_workers 8
```

See **Section 9e** for the full workflow with example output.

#### During training

```bash
# Reduce per-GPU batch size and increase grad_accum to keep effective batch size
--batch_size 32 --grad_accum 8

# Or use Decoder-Only to save VRAM (ViT frozen — no ViT gradients to store)
--freeze_encoder

# Disable torch.compile (it reserves extra VRAM for kernel cache)
# (omit --use_compile)
```

### Training is slow / HDF5 bottleneck

Make sure you have copied to `/dev/shm` before training. Verify with:

```bash
ls -lh /dev/shm/
# Should show train.h5 and val.h5
```

If `/dev/shm` does not have enough space, check:

```bash
df -h /dev/shm
free -h
```

### SPICE (disabled)

SPICE is **disabled** — Stanford CoreNLP servers are unreachable from the cluster.
SPICE does not appear in the `--check_metrics` report or in `metrics.json`.

All SPICE code is preserved in `train_blip_h5.py` as comments tagged `# [SPICE]`.
To re-enable in the future, uncomment all `# [SPICE]` blocks and ensure:
- Java 1.8+ is available (`java -version`)
- Stanford CoreNLP servers are reachable (or models pre-cached in `offline_models/spice_lib/`)

### `TRANSFORMERS_OFFLINE=1` but model still fails to load

The model was not fully downloaded. Re-run `--download_models` on the head node
and make sure `offline_models/blip-image-captioning-base/` contains
`config.json`, `pytorch_model.bin` (or `model.safetensors`), and
`preprocessor_config.json`.

### DataLoader workers crash (broken pipe / assert)

Reduce `--num_workers`:

```bash
--num_workers 4
```

Or disable multiprocessing entirely:

```bash
--num_workers 0
```

### DDP NCCL timeout

Ensure `--nproc-per-node` exactly matches the number of GPUs requested with `--gres`.
A mismatch causes ranks to hang waiting for each other.

---

## Quick-Reference: Common Commands

```bash
# ── HEAD NODE ──────────────────────────────────────────────────────────────

# Check GPU availability (ICF-Free partition)
sinfo -p ICF-Free -N -o "%.10N %.6D %.15C %.10m %.25f %.10G"

# Check CPU availability (ICF-Free partition)
sinfo -p ICF-Free -N -o "%.10N %.15C"

# Download all offline assets (first time only; SPICE step disabled)
python train_blip_h5.py --download_models --offline_models_dir ./offline_models

# ── COMPUTE NODE (after srun) ──────────────────────────────────────────────

# Allocate 3x A40, 48 CPUs
srun -p ICF-Free -w crannog06 --gres=gpu:a40:3 --cpus-per-task=48 --pty bash

# Copy dataset to RAM
cp fashiongen_256_256_train.h5      /dev/shm/train.h5
cp fashiongen_256_256_validation.h5 /dev/shm/val.h5

# Set offline mode
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Verify all metrics work before training (< 3 min, single process)
# (SPICE disabled — will not appear in report)
python train_blip_h5.py \
  --check_metrics \
  --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name

# ── RECOMMENDED: TRAIN FIRST, EVALUATE SEPARATELY (avoids eval OOM) ────────

# Step 1 — Train without evaluation (no --val_h5 needed)
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 --batch_size 64 --num_workers 14 --lr 5e-5 --grad_accum 4 \
  --train_only

# Step 2 — Evaluate a checkpoint (single process, one GPU, no torchrun)
python train_blip_h5.py \
  --eval_only \
  --checkpoint ./blip-image-captioning-base_FullFineTune_20260219_143022/ckpt_epoch3.pt \
  --val_h5     /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --batch_size 64 --num_workers 8
# → saves eval_epoch3.json next to the checkpoint

# ── COMBINED TRAINING + EVALUATION (use only if no OOM) ────────────────────

# Full Fine-Tuning — 3 GPUs
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --epochs 3 --batch_size 64 --num_workers 14 --lr 5e-5 --grad_accum 4

# Decoder-Only Fine-Tuning — 3 GPUs
torchrun --standalone --nnodes=1 --nproc-per-node=3 train_blip_h5.py \
  --train_h5 /dev/shm/train.h5 --val_h5 /dev/shm/val.h5 \
  --offline_models_dir ./offline_models \
  --caption_keys input_name \
  --freeze_encoder \
  --epochs 3 --batch_size 64 --num_workers 14 --lr 5e-5 --grad_accum 4
```
