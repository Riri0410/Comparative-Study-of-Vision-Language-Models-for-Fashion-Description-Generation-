# Comparative Study of Vision-Language Models for Fashion Description Generation

A repository that captures the pipeline, experiments, and evaluation infrastructure needed to fine-tune and benchmark two vision-language captioning backbones—BLIP and OFA—on the FashionGen dataset.

## Repository layout

- `train_blip_h5.py` / `train_ofa_h5.py`: standalone, production-grade training scripts that work offline via pre-downloaded models.
- `BLIP/` and `OFA/`: experiment-specific guides, config references, and logs for the corresponding backbone. See [BLIP/readme.md](BLIP/readme.md) and [OFA/readme.md](OFA/readme.md) for detailed cluster recipes.
- `runs_results/`: saved metrics and evaluations for every tuning strategy and run.
- `offline_models/`: locally cached checkpoints for the captioning models and metric backbones (RoBERTa, CLIP, open_clip).

## Requirements

Install the common dependencies once per environment (GPU-enabled with CUDA 11.8 recommended):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy h5py pillow tqdm transformers accelerate huggingface_hub
pip install pycocotools pycocoevalcap bert-score torchmetrics open_clip_torch
pip install peft pillow-simd           # optional: LoRA and faster JPEG
```

OFA also requires the custom fork of `transformers` described in [OFA/readme.md](OFA/readme.md) because the stock release does not register `OFAForConditionalGeneration`.

## Offline workflow (air-gapped clusters)

1. Download every model once on an internet-connected machine:

   ```bash
   python train_<backbone>_h5.py --download_models \
     --offline_models_dir ./offline_models \
     --model_name <model-id>
   ```

   The script saves the captioning backbone plus RoBERTa, HF CLIP, and open_clip weights under `offline_models/` (SPICE is intentionally disabled).

2. Copy FashionGen HDF5 files into RAM (`/dev/shm`) on the compute node, set `HF_DATASETS_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and launch training via `torchrun` or `python` as shown in the per-model guides.

## Data format

FashionGen HDF5 files must include at least one image tensor and the metadata fields that are later concatenated into captions (`category`, `subcategory`, `gender`, `department`, `composition`, `description`).

| Column | Description |
| --- | --- |
| `images` | JPEG/PNG bytes or raw uint8 arrays |
| `input_category` | Product category |
| `input_subcategory` | Product subcategory |
| `input_gender` | Gender label |
| `input_department` | Department |
| `input_composition` | Material/composition |
| `input_description` | Free-form description |

Passing `--image_key` and `--caption_keys` lets you adapt this loader to custom column names.

## Running BLIP

The BLIP script supports full fine-tuning, LoRA, mixed precision, multi-GPU DDP, and offline evaluation (CIDEr, METEOR, ROUGE-L, BLEU-1–4, BERTScore, CLIPScore). Run training via `torchrun --standalone --nproc_per_node=<gpus> train_blip_h5.py ...` and refer to [BLIP/readme.md](BLIP/readme.md) for cluster specific commands, pre- and post-training checks, and tuning strategies.

## Running OFA

OFA mirrors the BLIP pipeline but adds the requirement to install the OFA forked `transformers` package and exposes FrozenEncoder / LoRA modes in addition to full fine-tuning. The commands look very similar (`torchrun ... train_ofa_h5.py ...`); consult [OFA/readme.md](OFA/readme.md) for the preparation steps, evaluation-only modes, and recommended resource allocation on MLP/Edinburgh clusters.

## Shared CLI arguments

The training scripts accept a consistent set of flags for epochs, batch size, learning rate, scheduler warmup, LoRA hyperparameters, mixed precision (`--no_amp`), and generation settings (`--gen_max_new_tokens`, `--gen_num_beams`, `--conditional_prompt`). Use `--max_train_items` / `--max_val_items` for debugging subsets and `--resume_from` to pick up from a checkpoint.

## Evaluation metrics

| Metric | Library | Notes |
| --- | --- | --- |
| BLEU-1 … BLEU-4 | `pycocoevalcap` | n-gram precision |
| METEOR | `pycocoevalcap` | accounts for stemming |
| ROUGE-L | `pycocoevalcap` | longest common subsequence F1 |
| CIDEr | `pycocoevalcap` | consensus-based similarity |
| BERTScore (P/R/F1) | `bert-score` | semantic matching with RoBERTa-large |
| CLIPScore | `torchmetrics` + `open_clip_torch` | vision-language alignment |

SPICE is disabled in both scripts because it requires Java/internet access.

## Output directories

Each run produces a timestamped folder such as `blip-image-captioning-base_FullFineTune_YYYYMMDD_HHMMSS/` containing epoch checkpoints (`ckpt_epochN.pt`) and `metrics.json` with training loss, evaluation timing, peak VRAM, and all metric values. Keep these folders with the mode-specific logs under `runs_results/` for later comparison.

## Performance tips

- Use `--h5_in_memory` when running on multi-GPU setups so every worker reads from RAM instead of NFS.
- Raise `--num_workers` on machines with many CPU cores (e.g., 16) to reduce data loading latency.
- Combine smaller batches with `--grad_accum` to simulate larger global batches without hitting VRAM limits.
- Enable `--use_compile` (PyTorch 2.0+) after the first epoch to benefit from runtime graph fusion.

## Additional resources

- [BLIP guide](BLIP/readme.md)
- [OFA guide](OFA/readme.md)
- `runs_results/` for logged metrics per strategy
- `offline_models/` for cached checkpoints
