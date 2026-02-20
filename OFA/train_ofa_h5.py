#!/usr/bin/env python3
"""
train_ofa_h5.py — OFA fine-tuning for image captioning from HDF5 files.

Single-file, modular, production-grade training script with:
  - Three fine-tuning strategies:
      1. FullFineTune   — all parameters trainable (default, recommended)
      2. LoRA           — parameter-efficient low-rank adaptation (--use_lora)
      3. FrozenEncoder  — freeze vision encoder, only train text decoder (--freeze_encoder)
  - Four run modes (matching train_blip_h5.py):
      Normal training:   --train_h5 t.h5 --val_h5 v.h5
      Train-only:        --train_only   (skip eval, no val_h5 needed)
      Eval-only:         --eval_only --checkpoint ckpt.pt --val_h5 v.h5
      Metrics check:     --check_metrics --val_h5 v.h5
  - Multi-GPU support via DDP (torchrun)
  - Comprehensive evaluation: CIDEr, METEOR, ROUGE_L, BLEU-1..4, CLIPScore, BERTScore
    (SPICE DISABLED — requires Java + internet, incompatible with offline clusters)
  - Offline model loading for air-gapped GPU clusters
  - Clean output folder: <ModelName>_<Strategy>_<YYYYMMDD_HHMMSS>/
      ├── ckpt_epoch1.pt
      ├── ckpt_epoch2.pt
      └── metrics.json

=====================================================================
OFA INSTALLATION REQUIREMENTS
=====================================================================

OFA is NOT included in standard HuggingFace transformers. Install
the OFA-specific transformers fork FIRST:

    git clone --single-branch --branch feature/add_transformers \\
        https://github.com/OFA-Sys/OFA.git
    pip install OFA/transformers/

This installs a modified transformers that registers:
  - OFATokenizer
  - OFAForConditionalGeneration

Supported model IDs (weights on HuggingFace Hub):
  OFA-Sys/ofa-tiny    (~33M params,  resolution=256)
  OFA-Sys/ofa-medium  (~93M params,  resolution=256)
  OFA-Sys/ofa-base    (~180M params, resolution=384)
  OFA-Sys/ofa-large   (~470M params, resolution=480)
  OFA-Sys/ofa-huge    (~930M params, resolution=480)

OFA normalization: mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
(NOT ImageNet — every official OFA example uses this)

=====================================================================
DOWNLOAD WORKFLOW (two-step for offline clusters)
=====================================================================

Step 1 — Download models (machine WITH internet, OFA fork installed):

    python train_ofa_h5.py --download_models \\
        --offline_models_dir ./offline_models \\
        --model_name OFA-Sys/ofa-base

    If the OFA fork is NOT installed, the script falls back to
    huggingface_hub.snapshot_download(), which saves raw weights/tokenizer
    files. The fork is still required at training time to load the model.

Step 2 — Train on GPU cluster (NO internet needed):

    torchrun --standalone --nproc_per_node=8 train_ofa_h5.py \\
        --train_h5 train.h5 --val_h5 val.h5 \\
        --offline_models_dir ./offline_models

=====================================================================
FINE-TUNING STRATEGIES
=====================================================================

1. Full Fine-Tune (default, recommended):
     python train_ofa_h5.py --train_h5 train.h5 --val_h5 val.h5

2. LoRA (--use_lora) — ~1-5% trainable params:
     python train_ofa_h5.py --train_h5 train.h5 --val_h5 val.h5 --use_lora

3. Frozen Encoder (--freeze_encoder) — ~50% trainable params:
     python train_ofa_h5.py --train_h5 train.h5 --val_h5 val.h5 --freeze_encoder

=====================================================================
RECOMMENDED HYPERPARAMETERS (from official OFA scripts)
=====================================================================
  lr = 1e-5  (Stage 1 cross-entropy fine-tuning)
  label_smoothing = 0.1
  warmup_ratio = 0.06
  batch_size = 8 (per GPU), grad_accum = 4
  epochs = 5

=====================================================================

Dependencies:
    # CRITICAL: Install OFA's custom transformers fork FIRST
    git clone --single-branch --branch feature/add_transformers \\
        https://github.com/OFA-Sys/OFA.git
    pip install OFA/transformers/

    pip install torch torchvision accelerate h5py pillow numpy tqdm
    pip install pycocotools pycocoevalcap
    pip install bert-score torchmetrics open_clip_torch
    pip install peft                    # for LoRA
    pip install huggingface_hub         # for snapshot_download fallback
    pip install pillow-simd             # optional: AVX2-accelerated image ops
"""

import argparse
import gc
import io
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import get_cosine_schedule_with_warmup

# ============================================================================
# Section 1: OFA-specific Import Validation
# ============================================================================

# OFA uses a CUSTOM transformers fork — NOT standard HuggingFace transformers.
# Install: git clone --branch feature/add_transformers https://github.com/OFA-Sys/OFA.git
#          pip install OFA/transformers/

_OFA_AVAILABLE = False
_OFA_IMPORT_ERROR = ""
_OFA_MODEL_CLASS = None
_OFA_TOKENIZER_CLASS = None

try:
    from transformers import OFATokenizer, OFAForConditionalGeneration
    _OFA_AVAILABLE = True
    _OFA_MODEL_CLASS = OFAForConditionalGeneration
    _OFA_TOKENIZER_CLASS = OFATokenizer
except ImportError as e:
    _OFA_IMPORT_ERROR = str(e)
    try:
        from transformers import OFATokenizer, OFAModel
        _OFA_AVAILABLE = True
        _OFA_MODEL_CLASS = OFAModel
        _OFA_TOKENIZER_CLASS = OFATokenizer
    except ImportError as e2:
        _OFA_IMPORT_ERROR = (
            f"OFAForConditionalGeneration: {e} | OFAModel: {e2}\n"
            "OFA is NOT in standard transformers. Install the OFA fork:\n"
            "  git clone --single-branch --branch feature/add_transformers "
            "https://github.com/OFA-Sys/OFA.git\n"
            "  pip install OFA/transformers/"
        )

# PEFT (LoRA)
_PEFT_AVAILABLE = False
try:
    from peft import LoraConfig, get_peft_model, TaskType
    _PEFT_AVAILABLE = True
except ImportError:
    pass


# ============================================================================
# Section 2: Logging Setup
# ============================================================================

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logger = logging.getLogger("ofa_trainer")


def setup_logging(verbose: bool = True, log_file: Optional[str] = None) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    root.addHandler(console)

    if log_file is not None:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        root.addHandler(fh)

    for lib in ("transformers", "h5py", "PIL", "urllib3", "filelock"):
        logging.getLogger(lib).setLevel(logging.WARNING)


# ============================================================================
# Section 3: Optional Metric Dependencies (fail-safe imports)
# ============================================================================

_PYCOCO_AVAILABLE = False
try:
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    _PYCOCO_AVAILABLE = True
except ImportError:
    pass

_SPICE_AVAILABLE = False  # Disabled — Stanford CoreNLP servers unreachable

_BERTSCORE_AVAILABLE = False
try:
    from bert_score import score as bert_score_fn
    _BERTSCORE_AVAILABLE = True
except ImportError:
    pass

_CLIPSCORE_AVAILABLE = False
_CLIPSCORE_BACKEND = None
try:
    from torchmetrics.multimodal.clip_score import CLIPScore as _TorchCLIPScore
    _CLIPSCORE_AVAILABLE = True
    _CLIPSCORE_BACKEND = "torchmetrics"
except ImportError:
    try:
        import open_clip as _open_clip  # noqa: F401
        _CLIPSCORE_AVAILABLE = True
        _CLIPSCORE_BACKEND = "open_clip"
    except ImportError:
        pass


# ============================================================================
# Section 4: OFA Constants & Offline Model Management
# ============================================================================

# OFA normalization — from every official OFA example. NOT ImageNet values.
OFA_MEAN = (0.5, 0.5, 0.5)
OFA_STD  = (0.5, 0.5, 0.5)

# Default HuggingFace model IDs
OFA_DEFAULT_MODEL = "OFA-Sys/ofa-base"
BERTSCORE_DEFAULT_MODEL = "roberta-large"
CLIP_HF_MODEL = "openai/clip-vit-base-patch32"
OPEN_CLIP_ARCH = "ViT-B-32"
OPEN_CLIP_PRETRAINED = "openai"

# Official resolutions per model size (from OFA model cards and run_scripts/)
# ofa-base uses 384 (NOT 480 — that is for large/huge)
OFA_DEFAULT_RESOLUTIONS = {
    "ofa-tiny": 256,
    "ofa-medium": 256,
    "ofa-base": 384,
    "ofa-large": 480,
    "ofa-huge": 480,
}

_BERTSCORE_SUBDIR = "roberta-large"
_CLIP_HF_SUBDIR = "clip-vit-base-patch32"
_OPEN_CLIP_FILENAME = "open_clip_ViT-B-32.bin"


@dataclass
class OfflineModelPaths:
    ofa_dir: str = ""
    bertscore_dir: str = ""
    clip_hf_dir: str = ""
    open_clip_weights: str = ""


def _model_subdir_name(model_name: str) -> str:
    return re.sub(r"[^\w\-.]", "_", model_name.split("/")[-1])


def resolve_model_paths(offline_dir: str, ofa_model_name: str) -> OfflineModelPaths:
    paths = OfflineModelPaths()

    ofa_subdir = _model_subdir_name(ofa_model_name)
    ofa_local = os.path.join(offline_dir, ofa_subdir)
    if os.path.isdir(ofa_local):
        paths.ofa_dir = ofa_local
        logger.info(f"  OFA        : LOCAL  → {ofa_local}")
    else:
        paths.ofa_dir = ofa_model_name
        logger.info(f"  OFA        : ONLINE → {ofa_model_name}")

    bert_local = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if os.path.isdir(bert_local):
        paths.bertscore_dir = bert_local
        logger.info(f"  BERTScore  : LOCAL  → {bert_local}")
    else:
        paths.bertscore_dir = BERTSCORE_DEFAULT_MODEL
        logger.info(f"  BERTScore  : ONLINE → {BERTSCORE_DEFAULT_MODEL}")

    clip_local = os.path.join(offline_dir, _CLIP_HF_SUBDIR)
    if os.path.isdir(clip_local):
        paths.clip_hf_dir = clip_local
        logger.info(f"  CLIP (HF)  : LOCAL  → {clip_local}")
    else:
        paths.clip_hf_dir = CLIP_HF_MODEL
        logger.info(f"  CLIP (HF)  : ONLINE → {CLIP_HF_MODEL}")

    oc_local = os.path.join(offline_dir, _OPEN_CLIP_FILENAME)
    if os.path.isfile(oc_local):
        paths.open_clip_weights = oc_local
        logger.info(f"  open_clip  : LOCAL  → {oc_local}")
    else:
        paths.open_clip_weights = ""
        logger.info("  open_clip  : ONLINE (will download at runtime if needed)")

    return paths


def _check_ofa_available(context: str = ""):
    if not _OFA_AVAILABLE:
        msg = (
            "=" * 70 + "\n"
            f"FATAL: OFA custom transformers fork is NOT installed! ({context})\n\n"
            "OFA is NOT part of standard HuggingFace transformers.\n"
            "Install the OFA-specific fork:\n\n"
            "  git clone --single-branch --branch feature/add_transformers \\\n"
            "      https://github.com/OFA-Sys/OFA.git\n"
            "  pip install OFA/transformers/\n\n"
            f"Import error: {_OFA_IMPORT_ERROR}\n"
            "=" * 70
        )
        logger.error(msg)
        sys.exit(1)


def download_all_models(offline_dir: str, ofa_model_name: str) -> None:
    """Download all required models to offline_dir.

    Strategy:
      1. If the OFA transformers fork is installed, use OFAForConditionalGeneration
         + OFATokenizer to save a complete model directory (preferred).
      2. If the fork is NOT installed, fall back to huggingface_hub
         snapshot_download() which saves all raw files (pytorch_model.bin,
         config.json, vocab.json, merges.txt). The fork is still required at
         training time, but at least the weights are cached offline.

    Creates:
        offline_dir/
        ├── <ofa_short_name>/        OFA model + tokenizer
        ├── roberta-large/           BERTScore backbone
        ├── clip-vit-base-patch32/   HF CLIP for torchmetrics CLIPScore
        └── open_clip_ViT-B-32.bin  open_clip weights
    """
    os.makedirs(offline_dir, exist_ok=True)
    logger.info(f"Downloading all models to: {offline_dir}")

    # ---- 1. OFA model + tokenizer ----
    ofa_subdir = _model_subdir_name(ofa_model_name)
    ofa_dir = os.path.join(offline_dir, ofa_subdir)
    if not os.path.isdir(ofa_dir):
        if _OFA_AVAILABLE:
            logger.info(f"[1/4] Downloading OFA model via OFA fork: {ofa_model_name} ...")
            try:
                tokenizer = _OFA_TOKENIZER_CLASS.from_pretrained(ofa_model_name)
                model = _OFA_MODEL_CLASS.from_pretrained(ofa_model_name, use_cache=False)
                tokenizer.save_pretrained(ofa_dir)
                model.save_pretrained(ofa_dir)
                logger.info(f"  Saved to: {ofa_dir}")
                del model, tokenizer
            except Exception as e:
                logger.error(f"  OFA download via fork failed: {e}")
                logger.info("  Falling back to huggingface_hub snapshot_download ...")
                _snapshot_download_ofa(ofa_model_name, ofa_dir)
        else:
            logger.warning(
                "[1/4] OFA fork NOT installed — using huggingface_hub snapshot_download.\n"
                "      Raw model files will be saved. The OFA fork is still required at\n"
                "      training time to instantiate the model class."
            )
            _snapshot_download_ofa(ofa_model_name, ofa_dir)
    else:
        logger.info(f"[1/4] OFA already exists: {ofa_dir}")

    # ---- 2. BERTScore backbone (roberta-large) ----
    bert_dir = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if not os.path.isdir(bert_dir):
        logger.info(f"[2/4] Downloading BERTScore backbone: {BERTSCORE_DEFAULT_MODEL} ...")
        try:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(BERTSCORE_DEFAULT_MODEL)
            mdl = AutoModel.from_pretrained(BERTSCORE_DEFAULT_MODEL)
            tok.save_pretrained(bert_dir)
            mdl.save_pretrained(bert_dir)
            logger.info(f"  Saved to: {bert_dir}")
            del tok, mdl
        except Exception as e:
            logger.error(f"  BERTScore download failed: {e}")
    else:
        logger.info(f"[2/4] BERTScore backbone already exists: {bert_dir}")

    # ---- 3. HF CLIP model (for torchmetrics CLIPScore) ----
    clip_dir = os.path.join(offline_dir, _CLIP_HF_SUBDIR)
    if not os.path.isdir(clip_dir):
        logger.info(f"[3/4] Downloading HF CLIP model: {CLIP_HF_MODEL} ...")
        try:
            from transformers import CLIPModel, CLIPProcessor
            clip_model = CLIPModel.from_pretrained(CLIP_HF_MODEL)
            clip_proc = CLIPProcessor.from_pretrained(CLIP_HF_MODEL)
            clip_model.save_pretrained(clip_dir)
            clip_proc.save_pretrained(clip_dir)
            logger.info(f"  Saved to: {clip_dir}")
            del clip_model, clip_proc
        except Exception as e:
            logger.error(f"  CLIP download failed: {e}")
    else:
        logger.info(f"[3/4] HF CLIP already exists: {clip_dir}")

    # ---- 4. open_clip weights ----
    oc_path = os.path.join(offline_dir, _OPEN_CLIP_FILENAME)
    if not os.path.isfile(oc_path):
        logger.info(f"[4/4] Downloading open_clip {OPEN_CLIP_ARCH} ({OPEN_CLIP_PRETRAINED}) ...")
        try:
            import open_clip
            model, _, _ = open_clip.create_model_and_transforms(
                OPEN_CLIP_ARCH, pretrained=OPEN_CLIP_PRETRAINED
            )
            torch.save(model.state_dict(), oc_path)
            logger.info(f"  Saved to: {oc_path}")
            del model
        except ImportError:
            logger.warning("  open_clip not installed — skipping. pip install open_clip_torch")
        except Exception as e:
            logger.warning(f"  open_clip download failed: {e}")
    else:
        logger.info(f"[4/4] open_clip weights already exist: {oc_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("=" * 60)
    logger.info("Download complete. Contents:")
    for item in sorted(os.listdir(offline_dir)):
        full = os.path.join(offline_dir, item)
        if os.path.isdir(full):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, fns in os.walk(full) for f in fns
            )
            logger.info(f"  [DIR]  {item:40s}  ({size / 1e6:.0f} MB)")
        else:
            size = os.path.getsize(full)
            logger.info(f"  [FILE] {item:40s}  ({size / 1e6:.0f} MB)")
    logger.info("=" * 60)
    logger.info(
        "Copy this folder to your GPU cluster, then run:\n"
        f"  --offline_models_dir {os.path.abspath(offline_dir)}"
    )


def _snapshot_download_ofa(model_name: str, target_dir: str) -> None:
    """Fall-back: use huggingface_hub to download raw model files."""
    try:
        from huggingface_hub import snapshot_download
        logger.info(f"  snapshot_download({model_name!r}) → {target_dir}")
        snapshot_download(repo_id=model_name, local_dir=target_dir)
        logger.info(f"  Raw files saved to: {target_dir}")
        logger.info(
            "  NOTE: The OFA custom transformers fork is still required at training\n"
            "  time to instantiate the model class from these files.\n"
            "  Install: git clone --single-branch --branch feature/add_transformers "
            "https://github.com/OFA-Sys/OFA.git && pip install OFA/transformers/"
        )
    except ImportError:
        logger.error(
            "  huggingface_hub not installed — cannot fall back to snapshot_download.\n"
            "  pip install huggingface_hub\n"
            "  OR install the OFA fork first:\n"
            "    git clone --single-branch --branch feature/add_transformers "
            "https://github.com/OFA-Sys/OFA.git\n"
            "    pip install OFA/transformers/"
        )
        raise
    except Exception as e:
        logger.error(f"  snapshot_download failed: {e}")
        raise


# ============================================================================
# Section 5: Configuration
# ============================================================================

def get_fine_tuning_strategy(use_lora: bool, freeze_encoder: bool) -> str:
    if use_lora:
        return "LoRA"
    if freeze_encoder:
        return "FrozenEncoder"
    return "FullFineTune"


@dataclass
class TrainConfig:
    # Data
    train_h5: str = ""
    val_h5: str = ""
    image_key: Optional[str] = None
    caption_keys: Optional[List[str]] = None
    max_train_items: Optional[int] = None
    max_val_items: Optional[int] = None

    # Model
    model_name: str = OFA_DEFAULT_MODEL
    resume_from: Optional[str] = None
    h5_in_memory: bool = False

    # Offline models
    offline_models_dir: str = "./offline_models"

    # Hyperparameters (official OFA recommendations: lr=1e-5, label_smoothing=0.1)
    epochs: int = 5
    batch_size: int = 8
    num_workers: int = 8
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    max_text_len: int = 64
    resize: Optional[int] = None  # auto-detected from model size

    # Fine-tuning strategy flags
    use_lora: bool = False
    freeze_encoder: bool = False

    # LoRA parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: Optional[List[str]] = None
    lora_bias: str = "none"

    # OFA-specific
    ofa_prompt: str = " what does the image describe?"
    label_smoothing: float = 0.1

    # Generation
    gen_max_new_tokens: int = 64
    gen_num_beams: int = 4
    gen_no_repeat_ngram_size: int = 3

    # Misc
    seed: int = 42
    use_compile: bool = False
    no_amp: bool = False
    log_every: int = 20
    conditional_prompt: Optional[str] = None

    # Run modes
    train_only: bool = False
    eval_only: bool = False
    checkpoint: Optional[str] = None
    check_metrics: bool = False
    check_n_samples: int = 64

    # Derived (populated by build_config)
    strategy: str = ""
    run_dir: str = ""
    model_short_name: str = ""
    timestamp: str = ""
    model_paths: Optional[OfflineModelPaths] = None


def build_config(args: argparse.Namespace) -> TrainConfig:
    known = set(TrainConfig.__dataclass_fields__)
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in known})

    cfg.strategy = get_fine_tuning_strategy(cfg.use_lora, cfg.freeze_encoder)
    cfg.model_short_name = _model_subdir_name(cfg.model_name)
    cfg.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.run_dir = os.path.abspath(f"{cfg.model_short_name}_{cfg.strategy}_{cfg.timestamp}")
    os.makedirs(cfg.run_dir, exist_ok=True)

    # Auto-detect image resolution from model name
    if cfg.resize is None:
        for size_key, res in OFA_DEFAULT_RESOLUTIONS.items():
            if size_key in cfg.model_name.lower() or size_key in cfg.model_short_name.lower():
                cfg.resize = res
                break
        if cfg.resize is None:
            cfg.resize = 384  # safe default (ofa-base)
        logger.info(f"  Auto-detected image resolution: {cfg.resize}×{cfg.resize}")

    logger.info("Resolving model paths ...")
    cfg.model_paths = resolve_model_paths(cfg.offline_models_dir, cfg.model_name)

    return cfg


# ============================================================================
# Section 6: Distributed Utilities
# ============================================================================

def init_distributed() -> None:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        logger.info(f"DDP initialized: rank={dist.get_rank()}, world={dist.get_world_size()}")
    else:
        logger.info("Single-GPU / CPU mode (no DDP).")

def _is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()

def _rank() -> int:
    return dist.get_rank() if _is_dist() else 0

def _world() -> int:
    return dist.get_world_size() if _is_dist() else 1

def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))

def _is_main() -> bool:
    return _rank() == 0

def _barrier() -> None:
    if _is_dist():
        dist.barrier()

def _broadcast_obj(obj, src: int = 0):
    if not _is_dist():
        return obj
    container = [obj]
    dist.broadcast_object_list(container, src=src)
    return container[0]

def _gather_dicts(
        preds: Dict[int, str], gts: Dict[int, List[str]]
) -> Tuple[Dict[int, str], Dict[int, List[str]]]:
    if not _is_dist():
        return preds, gts
    gp = [None] * _world()
    gg = [None] * _world()
    dist.all_gather_object(gp, preds)
    dist.all_gather_object(gg, gts)
    mp, mg = {}, {}
    for d in gp:
        mp.update(d)
    for d in gg:
        mg.update(d)
    return mp, mg


# ============================================================================
# Section 7: Data — HDF5 Dataset, Image Decoding
# ============================================================================

_IMG_KEYS = ["images", "image", "inputimage", "input_image", "img", "imgs", "x", "pixel_values"]

DEFAULT_CAPTION_COLUMNS = [
    "input_category", "input_subcategory", "input_gender",
    "input_department", "input_composition", "input_description",
]


def _find_key(h5: h5py.File, candidates: List[str]) -> Optional[str]:
    keys = list(h5.keys())
    low = {k.lower(): k for k in keys}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    for c in candidates:
        for k in keys:
            if c.lower() in k.lower():
                return k
    return None


def detect_h5_keys(
        path: str, img_key: Optional[str], caption_keys: Optional[List[str]]
) -> Tuple[str, List[str]]:
    with h5py.File(path, "r") as f:
        ik = img_key or _find_key(f, _IMG_KEYS)
        if ik is None:
            raise KeyError(f"Cannot detect image key in '{path}'. Found: {list(f.keys())}. Use --image_key.")
        cks = caption_keys if caption_keys else DEFAULT_CAPTION_COLUMNS
        available = set(f.keys())
        missing = [k for k in cks if k not in available]
        if missing:
            raise KeyError(f"Caption columns {missing} not found in '{path}'. Available: {sorted(available)}.")
    logger.info(f"HDF5 '{path}': image_key='{ik}', caption_keys={cks}")
    return ik, cks


def build_caption_string(fields: Dict[str, str]) -> str:
    parts = []
    label_map = {
        "input_category": "category", "input_subcategory": "subcategory",
        "input_gender": "gender", "input_department": "department",
        "input_composition": "composition", "input_description": "description",
    }
    for col, val in fields.items():
        val = val.strip()
        if val:
            label = label_map.get(col, col.replace("input_", ""))
            parts.append(f"{label}: {val}")
    return ", ".join(parts) if parts else ""


def decode_image(img_arr) -> Image.Image:
    """Decode numpy array / bytes into PIL RGB image."""
    if isinstance(img_arr, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_arr)).convert("RGB")
    a = np.asarray(img_arr)
    if a.ndim == 1 and a.dtype == np.uint8:
        return Image.open(io.BytesIO(a.tobytes())).convert("RGB")
    if a.ndim == 3:
        if a.shape[0] == 3 and a.shape[2] != 3:
            a = np.ascontiguousarray(a.transpose(1, 2, 0))
        if a.dtype != np.uint8:
            a = (a * 255.0).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        return Image.fromarray(a, mode="RGB")
    return Image.open(io.BytesIO(a.tobytes())).convert("RGB")


def _decode_text(arr) -> str:
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="replace")
    if isinstance(arr, np.ndarray) and arr.dtype.kind in ("S", "O", "U"):
        if arr.size == 1:
            return _decode_text(arr.flat[0])
    return str(arr) if not isinstance(arr, str) else arr


class H5CaptionDataset(Dataset):
    def __init__(self, h5_path: str, image_key: str, caption_keys: List[str],
                 max_items: Optional[int] = None, in_memory: bool = False):
        self.h5_path = h5_path
        self.image_key = image_key
        self.caption_keys = caption_keys
        with h5py.File(h5_path, "r") as f:
            n = f[image_key].shape[0]
            for ck in caption_keys:
                n = min(n, f[ck].shape[0])
        self._len = min(n, max_items) if max_items else n
        self._h5 = None
        self._img = None
        self._cap_datasets: Dict[str, Any] = {}
        logger.info(f"Dataset '{h5_path}': {self._len} samples.")

    def __len__(self) -> int:
        return self._len

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True, rdcc_nbytes=10 * 1024 * 1024)
            self._img = self._h5[self.image_key]
            self._cap_datasets = {k: self._h5[k] for k in self.caption_keys}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._open()
        fields = {}
        for k in self.caption_keys:
            fields[k] = _decode_text(self._cap_datasets[k][idx]).strip()
        caption = build_caption_string(fields)
        return {"id": int(idx), "image": self._img[idx], "caption": caption}


# ============================================================================
# Section 8: OFA Image Transform & Collator
# ============================================================================

def build_ofa_image_transform(resolution: int, is_train: bool = True):
    """OFA image transform. Uses mean=std=[0.5,0.5,0.5] (NOT ImageNet)."""
    import torchvision.transforms as T
    if is_train:
        return T.Compose([
            T.Resize(resolution, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomCrop(resolution),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=OFA_MEAN, std=OFA_STD),
        ])
    else:
        return T.Compose([
            T.Resize(resolution, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(resolution),
            T.ToTensor(),
            T.Normalize(mean=OFA_MEAN, std=OFA_STD),
        ])


@dataclass
class OFACollator:
    """Collates raw dataset items into OFA-ready batches.

    OFA forward() key inputs:
      - input_ids:      tokenized prompt (B, src_len)
      - attention_mask: (B, src_len)
      - patch_images:   normalized image tensor (B, 3, H, W) — OFA normalization
      - labels:         tokenized target (B, tgt_len), pad tokens → -100

    NOTE: Do NOT pass decoder_input_ids manually. The OFA transformers fork
    creates them internally by right-shifting labels (standard seq2seq behavior).
    Passing them manually causes a double-shift and garbage outputs.

    NOTE: patch_masks is required for Fairseq-style OFA but NOT for the
    HuggingFace-style fork's generate() call. We pass it to forward() for
    training but skip it for generation.
    """
    tokenizer: Any
    max_text_len: int = 64
    resize: int = 384
    ofa_prompt: str = " what does the image describe?"
    train_transform: Any = None
    val_transform: Any = None
    is_train: bool = True

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        ids = [b["id"] for b in batch]
        captions = [b["caption"] for b in batch]
        B = len(batch)

        # Image processing
        transform = self.train_transform if self.is_train else self.val_transform
        patch_images = []
        for b in batch:
            img = decode_image(b["image"])
            if transform is not None:
                patch_images.append(transform(img))
            else:
                import torchvision.transforms.functional as TF
                img = img.resize((self.resize, self.resize), resample=Image.BICUBIC)
                t = TF.to_tensor(img)
                t = TF.normalize(t, list(OFA_MEAN), list(OFA_STD))
                patch_images.append(t)
        patch_images = torch.stack(patch_images, dim=0)  # (B, 3, H, W)

        # patch_masks: all True (every sample has an image)
        patch_masks = torch.tensor([True] * B)

        # Tokenize prompt (source)
        prompt_enc = self.tokenizer(
            [self.ofa_prompt] * B,
            return_tensors="pt", padding=True, truncation=True,
            max_length=self.max_text_len,
        )

        # Tokenize captions (target / labels)
        label_enc = self.tokenizer(
            captions,
            return_tensors="pt", padding=True, truncation=True,
            max_length=self.max_text_len,
        )
        labels = label_enc["input_ids"].clone()
        # Mask padding tokens — they do not contribute to loss
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": prompt_enc["input_ids"],
            "attention_mask": prompt_enc["attention_mask"],
            "patch_images": patch_images,
            "patch_masks": patch_masks,
            "labels": labels,
            "sample_ids": torch.tensor(ids, dtype=torch.long),
            "raw_captions": captions,
        }


# ============================================================================
# Section 9: Metrics
# ============================================================================

class MetricComputer:
    """Computes all captioning metrics using local model paths (offline-safe)."""

    def __init__(self, model_paths: OfflineModelPaths, device: str = "cuda"):
        self.device = device
        self.paths = model_paths
        self._log_availability()

    def _log_availability(self):
        info = {
            "BLEU/METEOR/ROUGE_L/CIDEr": _PYCOCO_AVAILABLE,
            "SPICE": False,  # Disabled — Stanford CoreNLP servers unreachable
            "BERTScore": _BERTSCORE_AVAILABLE,
            "CLIPScore": f"{_CLIPSCORE_BACKEND}" if _CLIPSCORE_AVAILABLE else False,
        }
        for name, avail in info.items():
            tag = str(avail) if avail else "UNAVAILABLE"
            logger.info(f"  Metric [{name}]: {tag}")

    @staticmethod
    def _pycoco(gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
        if not _PYCOCO_AVAILABLE:
            return {"_pycoco_error": "pycocoevalcap not installed"}
        ids = sorted(gts.keys())
        gts_d = {i: [{"caption": c} for c in gts[i]] for i in ids}
        res_d = {i: [{"caption": preds[i]}] for i in ids}
        tok = PTBTokenizer()
        gts_t, res_t = tok.tokenize(gts_d), tok.tokenize(res_d)
        scorers = [
            (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
            (Meteor(), "METEOR"), (Rouge(), "ROUGE_L"), (Cider(), "CIDEr"),
        ]
        out = {}
        for scorer, method in scorers:
            try:
                score, _ = scorer.compute_score(gts_t, res_t)
                if isinstance(method, list):
                    for s, m in zip(score, method):
                        out[m] = round(float(s), 6)
                else:
                    out[method] = round(float(score), 6)
            except Exception as e:
                logger.error(f"Error computing {method}: {e}")
                for m in (method if isinstance(method, list) else [method]):
                    out[m] = None
        return out

    def _bertscore(self, gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
        if not _BERTSCORE_AVAILABLE:
            return {"BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                    "_bertscore_note": "pip install bert-score"}
        ids = sorted(gts.keys())
        cands = [preds[i] for i in ids]
        refs = [gts[i][0] for i in ids]
        model_path = self.paths.bertscore_dir
        logger.info(f"    BERTScore using: {model_path}")
        try:
            P, R, F1 = bert_score_fn(
                cands, refs, model_type=model_path, num_layers=17, lang="en",
                device=self.device, verbose=False, batch_size=64,
                rescale_with_baseline=False, idf=False,
            )
            p_val = round(float(P.mean().item()), 6)
            r_val = round(float(R.mean().item()), 6)
            f1_val = round(float(F1.mean().item()), 6)
            logger.info(f"    BERTScore  P={p_val:.4f}  R={r_val:.4f}  F1={f1_val:.4f}")
            return {"BERTScore_P": p_val, "BERTScore_R": r_val, "BERTScore_F1": f1_val}
        except Exception as e:
            logger.error(f"BERTScore failed: {e}", exc_info=True)
            return {"BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                    "_bertscore_error": str(e)}

    def _clipscore(self, preds: Dict[int, str],
                   images: Optional[Dict[int, Image.Image]]) -> Dict[str, Any]:
        if not _CLIPSCORE_AVAILABLE:
            return {"CLIPScore": None, "_clipscore_note": "pip install torchmetrics open_clip_torch"}
        if not images:
            return {"CLIPScore": None, "_clipscore_note": "No images provided"}
        ids = sorted(preds.keys())
        if _CLIPSCORE_BACKEND == "torchmetrics":
            try:
                import torchvision.transforms as T
                clip_path = self.paths.clip_hf_dir
                logger.info(f"    CLIPScore (torchmetrics) model_name_or_path: {clip_path}")
                metric = _TorchCLIPScore(model_name_or_path=clip_path).to(self.device)
                transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
                for start in range(0, len(ids), 32):
                    batch_ids = ids[start:start + 32]
                    imgs_t, txts = [], []
                    for sid in batch_ids:
                        if sid in images:
                            imgs_t.append((transform(images[sid]) * 255).to(torch.uint8))
                            txts.append(preds[sid])
                    if imgs_t:
                        metric.update(torch.stack(imgs_t).to(self.device), txts)
                return {"CLIPScore": round(float(metric.compute().item()), 6)}
            except Exception as e:
                logger.warning(f"torchmetrics CLIPScore failed, trying open_clip: {e}")
        try:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(OPEN_CLIP_ARCH, pretrained="")
            weights_path = self.paths.open_clip_weights
            if weights_path and os.path.isfile(weights_path):
                logger.info(f"    CLIPScore (open_clip) loading weights: {weights_path}")
                model.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=True)
            else:
                logger.warning("    open_clip local weights not found, attempting online download ...")
                model, _, preprocess = open_clip.create_model_and_transforms(OPEN_CLIP_ARCH, pretrained=OPEN_CLIP_PRETRAINED)
            tokenizer = open_clip.get_tokenizer(OPEN_CLIP_ARCH)
            model = model.to(self.device).eval()
            scores = []
            with torch.no_grad():
                for sid in ids:
                    if sid not in images:
                        continue
                    img = preprocess(images[sid]).unsqueeze(0).to(self.device)
                    text = tokenizer([preds[sid]]).to(self.device)
                    img_f = model.encode_image(img)
                    txt_f = model.encode_text(text)
                    img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                    txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                    scores.append(max(100.0 * (img_f @ txt_f.T).squeeze().item(), 0.0))
            if scores:
                return {"CLIPScore": round(sum(scores) / len(scores), 6)}
            return {"CLIPScore": None}
        except Exception as e:
            logger.error(f"CLIPScore failed: {e}")
            return {"CLIPScore": None, "_clipscore_error": str(e)}

    def compute_all(self, gts, preds, images=None) -> Dict[str, Any]:
        logger.info(f"Computing metrics on {len(preds)} samples ...")
        result: Dict[str, Any] = {"num_samples": len(preds)}
        logger.info("  -> BLEU / METEOR / ROUGE_L / CIDEr")
        result.update(self._pycoco(gts, preds))
        result["SPICE"] = None  # disabled
        logger.info("  -> BERTScore")
        result.update(self._bertscore(gts, preds))
        logger.info("  -> CLIPScore")
        result.update(self._clipscore(preds, images))
        logger.info("  Metrics summary:")
        for k, v in result.items():
            if not k.startswith("_") and k != "num_samples":
                v_str = f"{v:.4f}" if isinstance(v, float) else str(v)
                logger.info(f"    {k:25s} = {v_str}")
        return result


# ============================================================================
# Section 10: Training Engine
# ============================================================================

class OFATrainingEngine:
    """Orchestrates data loading, training, evaluation, and checkpointing for OFA."""

    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            gpu_name = torch.cuda.get_device_name(self.device)
            gpu_mem = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            logger.info(f"GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")
        self._set_seed(self.cfg.seed + _rank())
        self.metrics_log: Dict[str, Any] = {
            "model_name": self.cfg.model_name,
            "fine_tuning_strategy": self.cfg.strategy,
            "epochs": {},
        }
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = self.val_loader = None
        self.train_sampler = self.val_sampler = None
        self.metric_computer = MetricComputer(
            model_paths=self.cfg.model_paths, device=str(self.device)
        )
        self.use_amp = False
        self.start_epoch = 1
        self._loss_fct = nn.CrossEntropyLoss(
            ignore_index=-100, label_smoothing=self.cfg.label_smoothing
        )

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _unwrap(m: nn.Module) -> nn.Module:
        return m.module if hasattr(m, "module") else m

    @staticmethod
    def _json_write(path: str, obj: Any):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: (
                o.item() if isinstance(o, np.generic) else
                o.tolist() if isinstance(o, np.ndarray) else
                o.detach().cpu().tolist() if torch.is_tensor(o) else str(o)
            ))
        os.replace(tmp, path)

    # ---- setup ----

    def _detect_keys(self) -> Tuple[str, List[str]]:
        if _is_main():
            if not self.cfg.train_h5:
                keys = detect_h5_keys(self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys)
            elif not self.cfg.val_h5:
                keys = detect_h5_keys(self.cfg.train_h5, self.cfg.image_key, self.cfg.caption_keys)
            else:
                ik_t, cks_t = detect_h5_keys(self.cfg.train_h5, self.cfg.image_key, self.cfg.caption_keys)
                ik_v, cks_v = detect_h5_keys(self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys)
                if ik_t != ik_v or cks_t != cks_v:
                    raise KeyError(f"Train keys ({ik_t},{cks_t}) != Val keys ({ik_v},{cks_v}).")
                keys = (ik_t, cks_t)
        else:
            keys = None
        return _broadcast_obj(keys)

    def _load_tokenizer(self):
        ofa_path = self.cfg.model_paths.ofa_dir
        logger.info(f"Loading OFATokenizer from: {ofa_path}")
        self.tokenizer = _OFA_TOKENIZER_CLASS.from_pretrained(ofa_path)

    def _build_dataloaders(self, imgk: str, capks: List[str]):
        self._load_tokenizer()
        res = self.cfg.resize
        train_transform = build_ofa_image_transform(res, is_train=True)
        val_transform = build_ofa_image_transform(res, is_train=False)

        train_collator = OFACollator(
            tokenizer=self.tokenizer, max_text_len=self.cfg.max_text_len,
            resize=res, ofa_prompt=self.cfg.ofa_prompt,
            train_transform=train_transform, val_transform=val_transform,
            is_train=True,
        )
        val_collator = OFACollator(
            tokenizer=self.tokenizer, max_text_len=self.cfg.max_text_len,
            resize=res, ofa_prompt=self.cfg.ofa_prompt,
            train_transform=train_transform, val_transform=val_transform,
            is_train=False,
        )

        mp_ctx = "fork" if sys.platform == "linux" else None
        wk = dict(
            num_workers=self.cfg.num_workers, pin_memory=True,
            persistent_workers=(self.cfg.num_workers > 0),
            prefetch_factor=4 if self.cfg.num_workers > 0 else None,
            multiprocessing_context=mp_ctx if self.cfg.num_workers > 0 else None,
        )

        if self.cfg.train_h5:
            train_ds = H5CaptionDataset(
                self.cfg.train_h5, imgk, capks, self.cfg.max_train_items,
                in_memory=self.cfg.h5_in_memory,
            )
            self.train_sampler = DistributedSampler(train_ds, shuffle=True) if _is_dist() else None
            self.train_loader = DataLoader(
                train_ds, batch_size=self.cfg.batch_size,
                sampler=self.train_sampler, shuffle=(self.train_sampler is None),
                drop_last=True, collate_fn=train_collator, **wk,
            )

        if self.cfg.val_h5 and not self.cfg.train_only:
            val_ds = H5CaptionDataset(
                self.cfg.val_h5, imgk, capks, self.cfg.max_val_items,
                in_memory=self.cfg.h5_in_memory,
            )
            self.val_sampler = DistributedSampler(val_ds, shuffle=False) if _is_dist() else None
            val_batch = self.cfg.batch_size * 2
            self.val_loader = DataLoader(
                val_ds, batch_size=val_batch,
                sampler=self.val_sampler, shuffle=False, drop_last=False,
                collate_fn=val_collator, **wk,
            )
            if self.train_loader is not None:
                logger.info(
                    f"Dataloaders ready — train: {len(self.train_loader)} batches (bs={self.cfg.batch_size}), "
                    f"val: {len(self.val_loader)} batches (bs={val_batch}), "
                    f"workers={self.cfg.num_workers}, prefetch=4"
                )
        elif self.train_loader is not None:
            logger.info(
                f"Dataloaders ready (train-only) — "
                f"train: {len(self.train_loader)} batches (bs={self.cfg.batch_size}), "
                f"workers={self.cfg.num_workers}, prefetch=4"
            )

    def _build_model(self):
        ofa_path = self.cfg.model_paths.ofa_dir
        logger.info(f"Loading OFA model ({_OFA_MODEL_CLASS.__name__}) from: {ofa_path}")
        t0 = time.time()

        # use_cache=False during training (avoids KV-cache memory overhead)
        self.model = _OFA_MODEL_CLASS.from_pretrained(ofa_path, use_cache=False)

        # Strategy: FrozenEncoder
        if self.cfg.freeze_encoder and not self.cfg.use_lora:
            frozen_count = 0
            encoder = getattr(self.model, "encoder", None)
            if encoder is not None:
                for param in encoder.parameters():
                    param.requires_grad = False
                    frozen_count += param.numel()
                logger.info(f"  FrozenEncoder: froze encoder ({frozen_count:,} params)")
            else:
                for name, param in self.model.named_parameters():
                    if "encoder" in name.lower() and "decoder" not in name.lower():
                        param.requires_grad = False
                        frozen_count += param.numel()
                logger.info(f"  FrozenEncoder: froze {frozen_count:,} encoder params by name matching")

        # Strategy: LoRA
        if self.cfg.use_lora:
            if not _PEFT_AVAILABLE:
                raise ImportError("LoRA requested but peft not installed. pip install peft")
            # OFA uses q_proj/v_proj/k_proj/out_proj in its attention layers
            target_modules = self.cfg.lora_target_modules or ["q_proj", "v_proj", "k_proj", "out_proj"]
            lora_config = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=target_modules,
                bias=self.cfg.lora_bias, inference_mode=False,
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
            logger.info(f"  LoRA applied: r={self.cfg.lora_r}, alpha={self.cfg.lora_alpha}, "
                        f"dropout={self.cfg.lora_dropout}, targets={target_modules}")

        self.model.to(self.device)
        load_time = time.time() - t0

        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            f"  Model loaded in {load_time:.1f}s  |  "
            f"Params: {total:,} total  {trainable:,} trainable  "
            f"({100 * trainable / total:.1f}%)  Strategy: {self.cfg.strategy}"
        )

        if _is_dist():
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[_local_rank()], output_device=_local_rank(),
                broadcast_buffers=False,
                find_unused_parameters=True,  # OFA has unused params (adaptive_softmax, patch_images_2, etc.)
            )
            logger.info("Wrapped with DistributedDataParallel.")

        if self.cfg.use_compile and self.device.type == "cuda":
            try:
                self.model = torch.compile(self.model, mode="max-autotune")
                logger.info("torch.compile enabled.")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

    def _build_optimizer(self):
        trainable_params = [p for p in self._unwrap(self.model).parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        steps_per_epoch = max(1, len(self.train_loader) // max(1, self.cfg.grad_accum))
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup = int(total_steps * self.cfg.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup, total_steps)
        logger.info(
            f"AdamW lr={self.cfg.lr} wd={self.cfg.weight_decay} "
            f"trainable_params={len(trainable_params):,} | "
            f"cosine: {warmup} warmup / {total_steps} total steps"
        )

    def _maybe_resume(self):
        if self.cfg.resume_from and os.path.exists(self.cfg.resume_from):
            logger.info(f"Resuming from: {self.cfg.resume_from}")
            ckpt = torch.load(self.cfg.resume_from, map_location="cpu")
            ckpt_strategy = ckpt.get("strategy", "FullFineTune")
            if ckpt_strategy != self.cfg.strategy:
                logger.warning(f"Checkpoint strategy='{ckpt_strategy}' != config='{self.cfg.strategy}'")
            self._unwrap(self.model).load_state_dict(ckpt["model"], strict=True)
            self.optimizer.load_state_dict(ckpt["optim"])
            self.scheduler.load_state_dict(ckpt["sched"])
            self.start_epoch = int(ckpt.get("epoch", 0)) + 1
            logger.info(f"Resumed — starting from epoch {self.start_epoch}")
        else:
            if self.cfg.resume_from:
                logger.warning(f"resume_from='{self.cfg.resume_from}' not found — starting fresh.")
            self.start_epoch = 1
        _barrier()

    # ---- training ----

    def _compute_loss(self, outputs, labels: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss from model outputs.

        OFAForConditionalGeneration from the HF fork may return loss directly
        (when labels are passed), or return logits only. We handle both cases:
          - If outputs.loss is not None, use it (the fork computed loss internally).
          - Otherwise, compute cross-entropy manually from outputs.logits.

        The fork's internal loss does NOT apply label smoothing, so we prefer
        the manual path with label_smoothing=0.1 (official OFA recommendation).
        """
        if hasattr(outputs, "logits") and outputs.logits is not None:
            logits = outputs.logits  # (B, tgt_len, vocab_size)
            loss = self._loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            return loss
        if hasattr(outputs, "loss") and outputs.loss is not None:
            return outputs.loss
        raise ValueError("OFA model returned neither logits nor loss. Check model class.")

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        # Keep frozen encoder in eval mode to avoid BN running-stat updates
        if self.cfg.freeze_encoder and not self.cfg.use_lora:
            encoder = getattr(self._unwrap(self.model), "encoder", None)
            if encoder is not None:
                encoder.eval()

        total_loss, n_steps = 0.0, 0
        smooth_loss, smooth_alpha = 0.0, 0.9
        self.optimizer.zero_grad(set_to_none=True)
        amp = self.use_amp and self.device.type == "cuda"
        total_batches = len(self.train_loader)
        t_start = time.time()

        pbar = tqdm(self.train_loader, disable=not _is_main(),
                    desc=f"Epoch {epoch}/{self.cfg.epochs} [train]", dynamic_ncols=True)

        for it, batch in enumerate(pbar):
            # Remove non-tensor fields before moving to device
            batch.pop("sample_ids", None)
            batch.pop("raw_captions", None)
            # OFAModel.forward() uses 'attention_mask' as the decoder self-attention mask,
            # not the encoder mask. The encoder builds its own padding mask from input_ids
            # internally.  Passing the encoder prompt mask here causes a shape mismatch
            # because its length == prompt_len while the causal mask is sized to tgt_len.
            batch.pop("attention_mask", None)

            # Pop labels (used for manual label-smoothing loss).
            # OFAModel (base model) has no 'labels' arg, so we must build
            # decoder_input_ids ourselves via a right-shift of the target tokens.
            labels = batch.pop("labels")
            _m = self._unwrap(self.model)
            _pad_id = _m.config.pad_token_id
            _bos_id = _m.config.decoder_start_token_id
            dec_ids = labels.new_zeros(labels.shape)
            dec_ids[:, 1:] = labels[:, :-1].clone()
            dec_ids[:, 0] = _bos_id
            dec_ids.masked_fill_(dec_ids == -100, _pad_id)
            batch["decoder_input_ids"] = dec_ids

            # Move tensors to device
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = self.model(**batch)
                    loss = self._compute_loss(outputs, labels) / self.cfg.grad_accum
            else:
                outputs = self.model(**batch)
                loss = self._compute_loss(outputs, labels) / self.cfg.grad_accum

            loss.backward()

            if (it + 1) % self.cfg.grad_accum == 0:
                if self.cfg.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.cfg.max_grad_norm,
                    )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                n_steps += 1
                step_loss = loss.detach().item() * self.cfg.grad_accum
                total_loss += step_loss
                smooth_loss = smooth_alpha * smooth_loss + (1 - smooth_alpha) * step_loss

                if _is_main() and n_steps % self.cfg.log_every == 0:
                    lr = self.scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    eta = (elapsed / (it + 1)) * (total_batches - it - 1)
                    throughput = (it + 1) * self.cfg.batch_size / elapsed if elapsed > 0 else 0
                    pbar.set_postfix(
                        loss=f"{smooth_loss:.4f}", lr=f"{lr:.2e}",
                        step=n_steps, samp_s=f"{throughput:.0f}", eta=f"{eta / 60:.1f}m"
                    )
                    logger.debug(
                        f"  step={n_steps} loss={step_loss:.4f} smooth={smooth_loss:.4f} "
                        f"lr={lr:.2e} throughput={throughput:.0f} samp/s"
                    )

        avg = total_loss / max(n_steps, 1)
        logger.info(
            f"Epoch {epoch} train done — avg_loss={avg:.4f} steps={n_steps} "
            f"time={(time.time() - t_start) / 60:.1f}min"
        )
        return avg

    # ---- evaluation ----

    @torch.inference_mode()
    def _generate_captions(self) -> Tuple[Dict[int, str], Dict[int, List[str]], Dict[int, Image.Image]]:
        self.model.eval()
        preds, gts, imgs = {}, {}, {}
        amp = self.use_amp and self.device.type == "cuda"

        # OFA de-normalization: pixel = tensor * 0.5 + 0.5
        mean = torch.tensor(OFA_MEAN).view(3, 1, 1)
        std = torch.tensor(OFA_STD).view(3, 1, 1)

        t_start = time.time()
        for batch in tqdm(self.val_loader, disable=not _is_main(),
                          desc="Generating", dynamic_ncols=True):
            sids = batch.pop("sample_ids").tolist()
            caps = batch.pop("raw_captions")
            batch.pop("labels", None)          # not needed for generation
            pv = batch.get("patch_images")     # keep for CLIPScore de-norm

            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device, non_blocking=True)

            # OFA HF-style generate():
            #   model.generate(input_ids, patch_images=..., num_beams=..., ...)
            # patch_masks is NOT passed to generate() — only needed for forward()
            gen_kw = dict(
                max_new_tokens=self.cfg.gen_max_new_tokens,
                num_beams=self.cfg.gen_num_beams,
                no_repeat_ngram_size=self.cfg.gen_no_repeat_ngram_size,
            )
            model_for_gen = self._unwrap(self.model)

            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_ids = model_for_gen.generate(
                        batch["input_ids"],
                        patch_images=batch.get("patch_images"),
                        **gen_kw,
                    )
            else:
                out_ids = model_for_gen.generate(
                    batch["input_ids"],
                    patch_images=batch.get("patch_images"),
                    **gen_kw,
                )

            texts = self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)

            for i, sid in enumerate(sids):
                preds[int(sid)] = texts[i].strip()
                gts[int(sid)] = [caps[i]]
                if _is_main() and pv is not None:
                    t = pv[i].cpu() * std + mean
                    arr = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    imgs[int(sid)] = Image.fromarray(arr)

        if _is_main() and preds:
            avg_len = sum(len(v.split()) for v in preds.values()) / len(preds)
            logger.info(
                f"  Generated {len(preds)} captions in {time.time() - t_start:.1f}s "
                f"(avg {avg_len:.1f} words)"
            )
            for sid in random.sample(sorted(preds), min(3, len(preds))):
                logger.info(f"    [id={sid}] pred: {preds[sid]!r}")
                logger.info(f"           gt  : {gts[sid][0]!r}")

        return preds, gts, imgs

    def _evaluate(self, epoch: int) -> Dict[str, Any]:
        logger.info(f"Epoch {epoch} — starting evaluation ...")
        t0 = time.time()
        preds, gts, imgs = self._generate_captions()
        _barrier()
        preds_all, gts_all = _gather_dicts(preds, gts)
        del preds, gts

        if not _is_main():
            del preds_all, gts_all, imgs
            gc.collect()
            return {}

        logger.info(f"  Gathered {len(preds_all)} predictions in {time.time() - t0:.1f}s")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = self.metric_computer.compute_all(gts_all, preds_all, images=imgs)
        del preds_all, gts_all, imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return metrics

    # ---- checkpoint / metrics ----

    def _save_checkpoint(self, epoch: int):
        path = os.path.join(self.cfg.run_dir, f"ckpt_epoch{epoch}.pt")
        if _is_main():
            tmp = path + ".tmp"
            torch.save({
                "epoch": epoch,
                "model": self._unwrap(self.model).state_dict(),
                "optim": self.optimizer.state_dict(),
                "sched": self.scheduler.state_dict(),
                "strategy": self.cfg.strategy,
                "use_lora": self.cfg.use_lora,
                "freeze_encoder": self.cfg.freeze_encoder,
            }, tmp)
            os.replace(tmp, path)
            logger.info(f"Checkpoint saved: {path}")
        _barrier()

    def _save_metrics(self):
        if _is_main():
            path = os.path.join(self.cfg.run_dir, "metrics.json")
            self._json_write(path, self.metrics_log)
            logger.info(f"Metrics JSON updated: {path}")

    # ---- check_metrics mode ----

    def run_metrics_check(self) -> bool:
        """Verify all metric tools work correctly — no training involved.

        Generates captions for --check_n_samples val images, runs the full
        metric pipeline, prints a PASS/FAIL/SKIP report, and saves
        metrics_check.json.

        Returns True if no hard failures.
        """
        n = self.cfg.check_n_samples

        logger.info("=" * 65)
        logger.info("MODE: Metrics Check  (no training)")
        logger.info(f"  Samples        : {n}")
        logger.info(f"  Val H5         : {self.cfg.val_h5}")
        logger.info(f"  Offline models : {self.cfg.offline_models_dir}")
        logger.info("=" * 65)

        if _is_main():
            imgk, capks = detect_h5_keys(self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys)
        else:
            imgk, capks = None, None
        imgk, capks = _broadcast_obj((imgk, capks))

        val_ds = H5CaptionDataset(self.cfg.val_h5, imgk, capks, max_items=n)
        self._load_tokenizer()

        res = self.cfg.resize
        val_transform = build_ofa_image_transform(res, is_train=False)
        collator = OFACollator(
            tokenizer=self.tokenizer, max_text_len=self.cfg.max_text_len,
            resize=res, ofa_prompt=self.cfg.ofa_prompt,
            val_transform=val_transform, is_train=False,
        )
        nw = min(self.cfg.num_workers, 4) if self.cfg.num_workers > 0 else 0
        mp_ctx = "fork" if sys.platform == "linux" else None
        self.val_loader = DataLoader(
            val_ds, batch_size=min(16, n), shuffle=False, drop_last=False,
            num_workers=nw, pin_memory=(self.device.type == "cuda"),
            prefetch_factor=2 if nw > 0 else None,
            persistent_workers=(nw > 0),
            multiprocessing_context=mp_ctx if nw > 0 else None,
            collate_fn=collator,
        )

        self._build_model()
        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")

        logger.info(f"Generating captions for {n} samples ...")
        preds, gts, imgs = self._generate_captions()
        _barrier()
        preds, gts = _gather_dicts(preds, gts)

        if not _is_main():
            return True

        logger.info("Running all metrics ...")
        metrics = self.metric_computer.compute_all(gts, preds, images=imgs)

        CHECKS = [
            ("BLEU_1",       ("_pycoco_error",),                       False),
            ("BLEU_2",       ("_pycoco_error",),                       False),
            ("BLEU_3",       ("_pycoco_error",),                       False),
            ("BLEU_4",       ("_pycoco_error",),                       False),
            ("METEOR",       ("_pycoco_error",),                       False),
            ("ROUGE_L",      ("_pycoco_error",),                       False),
            ("CIDEr",        ("_pycoco_error",),                       False),
            ("BERTScore_P",  ("_bertscore_note", "_bertscore_error"),  False),
            ("BERTScore_R",  ("_bertscore_note", "_bertscore_error"),  False),
            ("BERTScore_F1", ("_bertscore_note", "_bertscore_error"),  False),
            ("CLIPScore",    ("_clipscore_note", "_clipscore_error"),  False),
        ]

        rows = []
        hard_fail = False
        for key, note_keys, is_optional in CHECKS:
            val = metrics.get(key)
            note = next((str(metrics[k]) for k in note_keys if k in metrics and metrics[k]), "")
            if val is not None:
                status, detail = "PASS", f"{val:.4f}"
            elif is_optional:
                status, detail = "SKIP", (note or "not available")
            else:
                status, detail = "FAIL", (note or "returned None — check install")
                hard_fail = True
            rows.append((status, key, detail))

        logger.info("")
        logger.info("=" * 65)
        logger.info("METRICS CHECK REPORT")
        logger.info("=" * 65)
        logger.info(f"  {'Status':<6}  {'Metric':<20}  Value / Note")
        logger.info("  " + "-" * 60)
        for status, key, detail in rows:
            tag = {"PASS": "[PASS]", "SKIP": "[SKIP]", "FAIL": "[FAIL]"}[status]
            logger.info(f"  {tag}  {key:<20}  {detail}")
        logger.info("  " + "-" * 60)
        overall = "PASS" if not hard_fail else "FAIL"
        logger.info(f"  OVERALL: {overall}")
        logger.info("=" * 65)

        check_result = {
            "mode": "metrics_check",
            "timestamp": self.cfg.timestamp,
            "val_h5": self.cfg.val_h5,
            "n_samples": len(preds),
            "offline_models_dir": self.cfg.offline_models_dir,
            "metrics": metrics,
            "overall_pass": not hard_fail,
        }
        out_path = os.path.join(self.cfg.run_dir, "metrics_check.json")
        self._json_write(out_path, check_result)
        logger.info(f"  Full results saved to: {out_path}")
        return not hard_fail

    # ---- eval-only mode ----

    def run_eval_only(self) -> None:
        """Load a checkpoint and run full evaluation on val_h5.

        Results are saved as eval_epochN.json next to the checkpoint file.

        Usage:
            python train_ofa_h5.py \\
                --eval_only \\
                --checkpoint ./run_dir/ckpt_epoch3.pt \\
                --val_h5 val.h5 \\
                --offline_models_dir ./offline_models
        """
        ckpt_path = self.cfg.checkpoint
        out_dir = os.path.dirname(os.path.abspath(ckpt_path))

        logger.info("=" * 65)
        logger.info("MODE: Eval-Only")
        logger.info(f"  checkpoint : {ckpt_path}")
        logger.info(f"  val_h5     : {self.cfg.val_h5}")
        logger.info(f"  output dir : {out_dir}")
        logger.info("=" * 65)

        imgk, capks = detect_h5_keys(self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys)
        val_ds = H5CaptionDataset(
            self.cfg.val_h5, imgk, capks, self.cfg.max_val_items,
            in_memory=self.cfg.h5_in_memory,
        )

        self._load_tokenizer()
        res = self.cfg.resize
        val_transform = build_ofa_image_transform(res, is_train=False)
        collator = OFACollator(
            tokenizer=self.tokenizer, max_text_len=self.cfg.max_text_len,
            resize=res, ofa_prompt=self.cfg.ofa_prompt,
            val_transform=val_transform, is_train=False,
        )
        mp_ctx = "fork" if sys.platform == "linux" else None
        val_batch = self.cfg.batch_size * 2
        self.val_loader = DataLoader(
            val_ds, batch_size=val_batch, shuffle=False, drop_last=False,
            num_workers=self.cfg.num_workers, pin_memory=True,
            persistent_workers=(self.cfg.num_workers > 0),
            prefetch_factor=4 if self.cfg.num_workers > 0 else None,
            multiprocessing_context=mp_ctx if self.cfg.num_workers > 0 else None,
            collate_fn=collator,
        )
        logger.info(f"Val dataloader: {len(self.val_loader)} batches (bs={val_batch}, {len(val_ds)} samples)")

        # Load base model then overwrite with checkpoint weights
        ofa_path = self.cfg.model_paths.ofa_dir
        logger.info(f"Loading OFA base model from: {ofa_path}")
        self.model = _OFA_MODEL_CLASS.from_pretrained(ofa_path, use_cache=False)

        logger.info(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        ckpt_epoch = int(ckpt.get("epoch", -1))
        ckpt_strategy = ckpt.get("strategy", "unknown")
        ckpt_freeze = ckpt.get("freeze_encoder", None)
        ckpt_lora = ckpt.get("use_lora", None)
        self.model.load_state_dict(ckpt["model"], strict=True)
        logger.info(f"  Loaded: epoch={ckpt_epoch} strategy={ckpt_strategy} "
                    f"freeze_encoder={ckpt_freeze} use_lora={ckpt_lora}")
        del ckpt

        self.model = self.model.to(self.device)
        self.model.eval()
        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")

        logger.info("Generating captions ...")
        t0 = time.time()
        preds, gts, imgs = self._generate_captions()
        gen_time = time.time() - t0
        logger.info(f"Generation done — {len(preds)} samples in {gen_time:.1f}s")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Computing metrics ...")
        t1 = time.time()
        metrics = self.metric_computer.compute_all(gts, preds, images=imgs)
        metric_time = time.time() - t1
        logger.info(f"Metrics done in {metric_time:.1f}s")

        del preds, gts, imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        result = {
            "checkpoint": os.path.abspath(ckpt_path),
            "epoch": ckpt_epoch,
            "strategy": ckpt_strategy,
            "freeze_encoder": ckpt_freeze,
            "use_lora": ckpt_lora,
            "val_h5": os.path.abspath(self.cfg.val_h5),
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "gen_time_sec": round(gen_time, 2),
            "metric_time_sec": round(metric_time, 2),
            "metrics": metrics,
        }
        out_stem = f"eval_epoch{ckpt_epoch}" if ckpt_epoch >= 0 else "eval_results"
        out_path = os.path.join(out_dir, f"{out_stem}.json")
        self._json_write(out_path, result)
        logger.info(f"Results saved to: {out_path}")

        logger.info("=" * 65)
        logger.info("EVAL SUMMARY")
        logger.info(f"  checkpoint    : {ckpt_path}")
        logger.info(f"  epoch         : {ckpt_epoch}")
        logger.info(f"  strategy      : {ckpt_strategy}")
        logger.info(f"  num_samples   : {metrics.get('num_samples', '?')}")
        for k, v in metrics.items():
            if k == "num_samples" or k.startswith("_"):
                continue
            if v is not None:
                logger.info(f"  {k:<20}  {v:.4f}")
            else:
                logger.info(f"  {k:<20}  null")
        logger.info(f"  output        : {out_path}")
        logger.info("=" * 65)

    # ---- main loop ----

    def run(self):
        imgk, capks = self._detect_keys()
        self._build_dataloaders(imgk, capks)
        self._build_model()
        self._build_optimizer()
        self._maybe_resume()

        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")
        logger.info(f"AMP: {'enabled (bfloat16)' if self.use_amp else 'disabled'}")

        t_total = time.time()
        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            logger.info("=" * 60)
            logger.info(f"EPOCH {epoch} / {self.cfg.epochs}  [{self.cfg.strategy}]")
            logger.info("=" * 60)

            if self.train_sampler:
                self.train_sampler.set_epoch(epoch)
            if self.val_sampler:
                self.val_sampler.set_epoch(epoch)

            t0 = time.time()
            avg_loss = self._train_one_epoch(epoch)
            train_time = time.time() - t0
            _barrier()

            self._save_checkpoint(epoch)

            if self.cfg.train_only:
                if _is_main():
                    logger.info(
                        f"Epoch {epoch} summary — train_loss={avg_loss:.4f} "
                        f"train={train_time / 60:.1f}min  (eval skipped)"
                    )
                    self.metrics_log["epochs"][f"epoch_{epoch}"] = {
                        "train_loss": round(avg_loss, 6),
                        "train_time_sec": round(train_time, 2),
                        "eval_skipped": True,
                    }
                    self._save_metrics()
                _barrier()
                continue

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            t1 = time.time()
            metrics = self._evaluate(epoch)
            eval_time = time.time() - t1

            if _is_main():
                vram = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                logger.info(
                    f"Epoch {epoch} summary — loss={avg_loss:.4f} "
                    f"train={train_time / 60:.1f}min eval={eval_time / 60:.1f}min "
                    f"peak_vram={vram:.2f}GB"
                )
                self.metrics_log["epochs"][f"epoch_{epoch}"] = {
                    "train_loss": round(avg_loss, 6),
                    "train_time_sec": round(train_time, 2),
                    "eval_time_sec": round(eval_time, 2),
                    "peak_vram_gb": round(vram, 3),
                    "metrics": metrics,
                }
                self._save_metrics()
            _barrier()

        logger.info(
            f"All epochs complete. Total: {(time.time() - t_total) / 60:.1f}min. "
            f"Output: {self.cfg.run_dir}"
        )


# ============================================================================
# Section 11: CLI Entry Point
# ============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Fine-tune OFA for image captioning (HDF5). "
            "Requires OFA custom transformers fork. "
            "Supports FullFineTune, LoRA, and FrozenEncoder strategies."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "PREREQUISITE — Install OFA custom transformers fork:\n"
            "  git clone --single-branch --branch feature/add_transformers "
            "https://github.com/OFA-Sys/OFA.git\n"
            "  pip install OFA/transformers/\n\n"
            "FINE-TUNING STRATEGIES:\n"
            "  Full (default): python train_ofa_h5.py --train_h5 t.h5 --val_h5 v.h5\n"
            "  LoRA:           python train_ofa_h5.py --train_h5 t.h5 --val_h5 v.h5 --use_lora\n"
            "  FrozenEncoder:  python train_ofa_h5.py --train_h5 t.h5 --val_h5 v.h5 --freeze_encoder\n\n"
            "RUN MODES:\n"
            "  Train-only:     python train_ofa_h5.py --train_h5 t.h5 --train_only\n"
            "  Eval-only:      python train_ofa_h5.py --eval_only --checkpoint ckpt.pt --val_h5 v.h5\n"
            "  Metrics check:  python train_ofa_h5.py --check_metrics --val_h5 v.h5\n\n"
            "OFFLINE WORKFLOW:\n"
            "  1. Download:  python train_ofa_h5.py --download_models --offline_models_dir ./offline_models\n"
            "  2. Train:     torchrun ... train_ofa_h5.py --train_h5 t.h5 --val_h5 v.h5 "
            "--offline_models_dir ./offline_models\n"
        ),
    )

    ap.add_argument("--download_models", action="store_true",
                    help="Download all required models to --offline_models_dir and exit.")

    g = ap.add_argument_group("Offline Models")
    g.add_argument("--offline_models_dir", type=str, default="./offline_models")

    g = ap.add_argument_group("Data")
    g.add_argument("--train_h5", type=str, default=None)
    g.add_argument("--val_h5", type=str, default=None)
    g.add_argument("--image_key", type=str, default=None)
    g.add_argument("--caption_keys", type=str, nargs="*", default=None)
    g.add_argument("--h5_in_memory", action="store_true")
    g.add_argument("--max_train_items", type=int, default=None)
    g.add_argument("--max_val_items", type=int, default=None)

    g = ap.add_argument_group("Model")
    g.add_argument("--model_name", type=str, default=OFA_DEFAULT_MODEL,
                   help="OFA model ID: OFA-Sys/ofa-{tiny,medium,base,large,huge}")
    g.add_argument("--resume_from", type=str, default=None)

    g = ap.add_argument_group("Fine-Tuning Strategy")
    g.add_argument("--use_lora", action="store_true",
                   help="LoRA — ~1-5%% trainable params")
    g.add_argument("--freeze_encoder", action="store_true",
                   help="Freeze encoder, train only decoder — ~50%% trainable params")

    g = ap.add_argument_group("LoRA Configuration")
    g.add_argument("--lora_r", type=int, default=16)
    g.add_argument("--lora_alpha", type=int, default=32)
    g.add_argument("--lora_dropout", type=float, default=0.1)
    g.add_argument("--lora_target_modules", type=str, nargs="+", default=None)
    g.add_argument("--lora_bias", type=str, default="none", choices=["none", "all", "lora_only"])

    g = ap.add_argument_group("Training Hyperparameters")
    g.add_argument("--epochs", type=int, default=5,
                   help="Number of epochs. Official OFA recommendation: 5 (default: 5)")
    g.add_argument("--batch_size", type=int, default=8,
                   help="Per-GPU batch size. Official OFA: 8, grad_accum=4 (default: 8)")
    g.add_argument("--num_workers", type=int, default=8)
    g.add_argument("--lr", type=float, default=1e-5,
                   help="Learning rate. Official OFA Stage-1 recommendation: 1e-5 (default: 1e-5)")
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--warmup_ratio", type=float, default=0.06,
                   help="Warmup ratio. Official OFA: 0.06 (default: 0.06)")
    g.add_argument("--grad_accum", type=int, default=4,
                   help="Gradient accumulation. Official OFA: 4 (default: 4)")
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--max_text_len", type=int, default=64)
    g.add_argument("--resize", type=int, default=None,
                   help="Image resolution. Auto-detected per model size if not set.")
    g.add_argument("--label_smoothing", type=float, default=0.1,
                   help="Label smoothing. Official OFA: 0.1 (default: 0.1)")

    g = ap.add_argument_group("OFA-specific")
    g.add_argument("--ofa_prompt", type=str, default=" what does the image describe?",
                   help="OFA captioning prompt (note the leading space)")

    g = ap.add_argument_group("Generation")
    g.add_argument("--gen_max_new_tokens", type=int, default=64)
    g.add_argument("--gen_num_beams", type=int, default=4)
    g.add_argument("--gen_no_repeat_ngram_size", type=int, default=3)

    g = ap.add_argument_group("Misc")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--use_compile", action="store_true")
    g.add_argument("--no_amp", action="store_true")
    g.add_argument("--log_every", type=int, default=20)
    g.add_argument("--conditional_prompt", type=str, default=None)

    g = ap.add_argument_group("Metrics Check")
    g.add_argument("--check_metrics", "--checkmetrics", action="store_true",
                   help=(
                       "Run a quick offline metrics check instead of training. "
                       "Only --val_h5 required."
                   ))
    g.add_argument("--check_n_samples", type=int, default=64)

    g = ap.add_argument_group("Train-Only / Eval-Only Modes")
    g.add_argument("--train_only", action="store_true",
                   help="Train without running evaluation. --val_h5 not needed.")
    g.add_argument("--eval_only", action="store_true",
                   help="Skip training, run full evaluation on --val_h5 using --checkpoint.")
    g.add_argument("--checkpoint", type=str, default=None,
                   help="Path to a .pt checkpoint for --eval_only mode.")

    return ap.parse_args()


def main():
    args = parse_args()
    setup_logging(verbose=True)

    # ---- Download mode ----
    if args.download_models:
        logger.info("=" * 70)
        logger.info("MODE: Download Models for Offline Use")
        logger.info("=" * 70)
        download_all_models(args.offline_models_dir, args.model_name)
        logger.info("Done. Copy the offline_models directory to your GPU cluster.")
        return

    # ---- Mutual-exclusion guard ----
    mode_flags = [
        getattr(args, "check_metrics", False),
        getattr(args, "train_only", False),
        getattr(args, "eval_only", False),
    ]
    if sum(bool(f) for f in mode_flags) > 1:
        logger.error("--check_metrics, --train_only, and --eval_only are mutually exclusive.")
        sys.exit(1)

    # ---- Validate OFA installation (not needed for download-only) ----
    _check_ofa_available("training")

    # ---- Metrics check mode ----
    if args.check_metrics:
        if not args.val_h5:
            logger.error("--val_h5 is required for --check_metrics.")
            sys.exit(1)
        logger.info("=" * 70)
        logger.info("OFA Metrics Check — Starting")
        logger.info("=" * 70)
        config = build_config(args)
        engine = OFATrainingEngine(config)
        passed = engine.run_metrics_check()
        sys.exit(0 if passed else 1)

    # ---- Eval-only mode ----
    if args.eval_only:
        if not args.val_h5:
            logger.error("--val_h5 is required for --eval_only.")
            sys.exit(1)
        if not args.checkpoint:
            logger.error("--checkpoint is required for --eval_only.")
            sys.exit(1)
        if not os.path.isfile(args.checkpoint):
            logger.error(f"Checkpoint not found: {args.checkpoint}")
            sys.exit(1)
        config = build_config(args)
        engine = OFATrainingEngine(config)
        engine.run_eval_only()
        return

    # ---- Train-only mode ----
    if args.train_only:
        if not args.train_h5:
            logger.error("--train_h5 is required for --train_only.")
            sys.exit(1)
    else:
        # Normal training — both files required
        if not args.train_h5 or not args.val_h5:
            logger.error(
                "--train_h5 and --val_h5 are required for training. "
                "Use --train_only to train without evaluation, or "
                "--eval_only to evaluate a saved checkpoint."
            )
            sys.exit(1)

    if args.use_lora and args.freeze_encoder:
        logger.warning("Both --use_lora and --freeze_encoder set. LoRA takes priority.")

    init_distributed()
    setup_logging(verbose=_is_main())

    logger.info("=" * 70)
    logger.info("OFA Fine-Tuning — Starting")
    logger.info("=" * 70)

    config = build_config(args)
    logger.info(f"  Model          : {config.model_name}")
    logger.info(f"  Model class    : {_OFA_MODEL_CLASS.__name__}")
    logger.info(f"  Strategy       : {config.strategy}")
    logger.info(f"  Epochs         : {config.epochs}")
    logger.info(f"  Batch          : {config.batch_size} × {config.grad_accum} grad_accum")
    logger.info(f"  LR             : {config.lr}")
    logger.info(f"  Label smoothing: {config.label_smoothing}")
    logger.info(f"  Image size     : {config.resize}×{config.resize}")
    logger.info(f"  Normalization  : mean={OFA_MEAN}, std={OFA_STD}")
    logger.info(f"  OFA prompt     : {config.ofa_prompt!r}")
    logger.info(f"  Eval after epochs: {'no (--train_only)' if config.train_only else 'yes'}")
    logger.info(f"  Offline dir    : {config.offline_models_dir}")
    logger.info(f"  Output         : {config.run_dir}")

    engine = OFATrainingEngine(config)
    engine.run()

    logger.info("=" * 70)
    logger.info("OFA Fine-Tuning — Complete")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
