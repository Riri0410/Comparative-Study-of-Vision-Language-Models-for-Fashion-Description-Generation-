#!/usr/bin/env python3
"""
train_blip_h5.py — BLIP fine-tuning for image captioning from HDF5 files.

BLIP ONLY (BlipForConditionalGeneration).  No BLIP-2, no other models.

Two fine-tuning strategies (selected at runtime):

  1. Full Fine-Tuning  [DEFAULT]
       Both the ViT encoder AND the BERT decoder are trained end-to-end.
       Best metric performance (highest CIDEr / BERTScore / CLIPScore).
       Recommended: lr=5e-5, grad_accum=4, 1-3 epochs with early stopping.
       Usage: (no extra flag — this is the default)

  2. Decoder-Only Fine-Tuning  [--freeze_encoder]
       ViT encoder is completely frozen; only the BERT decoder is updated.
       ~5% faster and lower VRAM usage.  Performs within ~0.006 cosine
       similarity of full fine-tuning when ViT features generalise well
       (e.g., fashion datasets: web-pre-trained ViT features transfer fine).
       Usage: --freeze_encoder

Evaluation metrics (ALL computed fully offline — no internet required):
  BLEU-1 / BLEU-2 / BLEU-3 / BLEU-4     via pycocoevalcap
  METEOR                                  via pycocoevalcap
  ROUGE_L                                 via pycocoevalcap
  CIDEr                                   via pycocoevalcap
  SPICE                                   DISABLED — Stanford CoreNLP servers
                                          unreachable; code preserved as comments
  BERTScore (Precision / Recall / F1)     via bert-score (roberta-large)
  CLIPScore                               via torchmetrics or open_clip

============================================================================
OFFLINE WORKFLOW — two steps
============================================================================

Step 1 — Download all required models on a machine WITH internet:

    python train_blip_h5.py --download_models \\
        --offline_models_dir ./offline_models \\
        --model_name Salesforce/blip-image-captioning-base

    Creates:
        offline_models/
        ├── blip-image-captioning-base/   BLIP model + processor
        ├── roberta-large/                BERTScore backbone
        ├── clip-vit-base-patch32/        HF CLIP for torchmetrics CLIPScore
        ├── open_clip_ViT-B-32.bin        open_clip weights for CLIPScore
        └── spice_lib/                    SPICE JAR + lib/ + Stanford CoreNLP models

Step 2 — Train on GPU cluster (NO internet needed):

    # Full Fine-Tuning (default)
    torchrun --standalone --nproc_per_node=8 train_blip_h5.py \\
        --train_h5 train.h5 --val_h5 val.h5 \\
        --offline_models_dir ./offline_models

    # Decoder-Only Fine-Tuning
    torchrun --standalone --nproc_per_node=8 train_blip_h5.py \\
        --train_h5 train.h5 --val_h5 val.h5 \\
        --offline_models_dir ./offline_models \\
        --freeze_encoder

============================================================================
Output layout:
    <ModelShortName>_<Strategy>_<YYYYMMDD_HHMMSS>/
        ├── ckpt_epoch1.pt    (model + optimizer + scheduler state)
        ├── ckpt_epoch2.pt
        ├── ckpt_epoch3.pt
        └── metrics.json      (all evaluation metrics per epoch)

Performance optimizations:
  - Optimized decode_image: fast-path CHW→HWC transpose
  - prefetch_factor=4 for DataLoader workers
  - Validation DataLoader uses 2× batch size (no gradients)
  - torch.inference_mode() on generation pass
  - cudnn.benchmark=True for auto-tuned convolution kernels
  - multiprocessing_context='fork' on Linux for faster worker startup
  - torch.cuda.empty_cache() between train and eval phases
  - AMP bfloat16 mixed precision via torch.autocast
  - Exponentially-smoothed loss display, ETA and throughput in tqdm

Dependencies:
    pip install torch torchvision transformers accelerate h5py pillow numpy tqdm
    pip install pycocotools pycocoevalcap
    pip install bert-score torchmetrics open_clip_torch
    pip install pillow-simd  # optional: AVX2-accelerated image decode
    Java 1.8+ required for SPICE (skipped gracefully if Java is absent)
"""

import argparse
import gc
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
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
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

# ============================================================================
# Section 1: Logging Setup
# ============================================================================

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logger = logging.getLogger("blip_trainer")


def setup_logging(verbose: bool = True, log_file: Optional[str] = None) -> None:
    """Configure root logger. Only main rank gets console INFO; others get WARNING."""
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
# Section 2: Optional Metric Dependencies (fail-safe imports)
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

# SPICE disabled — Stanford CoreNLP servers are unreachable on the target cluster.
# Code is preserved here for future use if connectivity is restored.
# To re-enable: uncomment the block below and all other `# [SPICE]` sections.
#
# _SPICE_AVAILABLE = False
# try:
#     from pycocoevalcap.spice.spice import Spice
#     _SPICE_AVAILABLE = True
# except ImportError:
#     pass
_SPICE_AVAILABLE = False  # forced off — Stanford CoreNLP servers unreachable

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
# Section 3: Offline Model Management
# ============================================================================

# HuggingFace model IDs for all components
BLIP_DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"
BERTSCORE_DEFAULT_MODEL = "roberta-large"
CLIP_HF_MODEL = "openai/clip-vit-base-patch32"
OPEN_CLIP_ARCH = "ViT-B-32"
OPEN_CLIP_PRETRAINED = "openai"

# Subfolder / filename names inside offline_models_dir
_BERTSCORE_SUBDIR = "roberta-large"
_CLIP_HF_SUBDIR = "clip-vit-base-patch32"
_OPEN_CLIP_FILENAME = "open_clip_ViT-B-32.bin"
_SPICE_LIB_SUBDIR = "spice_lib"


@dataclass
class OfflineModelPaths:
    """Resolved local paths for all models. Populated by resolve_model_paths()."""
    blip_dir: str = ""          # BLIP model + processor
    bertscore_dir: str = ""     # roberta-large for BERTScore
    clip_hf_dir: str = ""       # HF CLIP model for torchmetrics CLIPScore
    open_clip_weights: str = "" # .bin file for open_clip CLIPScore
    spice_lib_dir: str = ""     # offline backup of SPICE JAR + dependency JARs


def resolve_model_paths(offline_dir: str, blip_model_name: str) -> OfflineModelPaths:
    """Resolve offline model paths. Uses offline directory if present,
    otherwise falls back to HuggingFace model IDs (requires internet)."""

    paths = OfflineModelPaths()

    # BLIP — subfolder derived from model_name
    blip_subdir = re.sub(r"[^\w\-.]", "_", blip_model_name.split("/")[-1])
    blip_local = os.path.join(offline_dir, blip_subdir)
    if os.path.isdir(blip_local):
        paths.blip_dir = blip_local
        logger.info(f"  BLIP       : LOCAL  → {blip_local}")
    else:
        paths.blip_dir = blip_model_name
        logger.info(f"  BLIP       : ONLINE → {blip_model_name}")

    # BERTScore backbone (roberta-large)
    bert_local = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if os.path.isdir(bert_local):
        paths.bertscore_dir = bert_local
        logger.info(f"  BERTScore  : LOCAL  → {bert_local}")
    else:
        paths.bertscore_dir = BERTSCORE_DEFAULT_MODEL
        logger.info(f"  BERTScore  : ONLINE → {BERTSCORE_DEFAULT_MODEL}")

    # CLIPScore — HF CLIP for torchmetrics
    clip_local = os.path.join(offline_dir, _CLIP_HF_SUBDIR)
    if os.path.isdir(clip_local):
        paths.clip_hf_dir = clip_local
        logger.info(f"  CLIP (HF)  : LOCAL  → {clip_local}")
    else:
        paths.clip_hf_dir = CLIP_HF_MODEL
        logger.info(f"  CLIP (HF)  : ONLINE → {CLIP_HF_MODEL}")

    # open_clip weights file
    oc_local = os.path.join(offline_dir, _OPEN_CLIP_FILENAME)
    if os.path.isfile(oc_local):
        paths.open_clip_weights = oc_local
        logger.info(f"  open_clip  : LOCAL  → {oc_local}")
    else:
        paths.open_clip_weights = ""
        logger.info("  open_clip  : ONLINE (will download at runtime if needed)")

    # SPICE lib dir (JAR + dependency JARs)
    spice_local = os.path.join(offline_dir, _SPICE_LIB_SUBDIR)
    if os.path.isdir(spice_local):
        paths.spice_lib_dir = spice_local
        logger.info(f"  SPICE lib  : LOCAL  → {spice_local}")
    else:
        paths.spice_lib_dir = ""
        logger.info("  SPICE lib  : not cached (will use pycocoevalcap package dir)")

    return paths


# [SPICE] Helper functions disabled — Stanford CoreNLP servers unreachable.
# Uncomment all `# [SPICE]` sections to restore SPICE evaluation.
#
# def _get_spice_pkg_dir() -> Optional[str]:
#     """Return the directory of the installed pycocoevalcap spice module, or None."""
#     try:
#         import pycocoevalcap.spice.spice as _sm
#         return os.path.dirname(os.path.abspath(_sm.__file__))
#     except ImportError:
#         return None
#
#
# def _check_java() -> bool:
#     """Return True if Java 1.8+ is available on PATH."""
#     try:
#         r = subprocess.run(
#             ["java", "-version"],
#             capture_output=True, timeout=10,
#         )
#         return r.returncode == 0
#     except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
#         return False
#
#
# def _ensure_spice_offline(offline_dir: str) -> bool:
#     """Ensure ALL SPICE assets (JAR, lib/, CoreNLP models) are present in the
#     pycocoevalcap spice package directory.
#
#     Copies every non-Python item present in offline_dir/spice_lib/ that is
#     missing from pkg_dir.  This covers spice-1.0.jar, lib/, and the Stanford
#     CoreNLP model directory that gets downloaded on the first compute_score()
#     call (e.g. stanford-corenlp-full-2015-12-09/).
#
#     The function never exits early on "jar + lib present" because there may be
#     additional CoreNLP assets in the backup that still need to be restored.
#
#     Returns True if the SPICE JAR is present afterwards.
#     """
#     pkg_dir = _get_spice_pkg_dir()
#     if pkg_dir is None:
#         return False  # pycocoevalcap not installed
#
#     backup_dir = os.path.join(offline_dir, _SPICE_LIB_SUBDIR)
#     if not os.path.isdir(backup_dir):
#         jar_target = os.path.join(pkg_dir, "spice-1.0.jar")
#         if os.path.isfile(jar_target):
#             return True
#         logger.warning(
#             f"SPICE JAR not found in pycocoevalcap dir ({pkg_dir}) "
#             f"and no offline backup at {backup_dir}. "
#             "SPICE will be skipped. Run --download_models first."
#         )
#         return False
#
#     _SKIP_SUFFIXES = (".py", ".pyc", ".pyo")
#     _SKIP_NAMES    = {"__pycache__"}
#     try:
#         restored = []
#         for item in os.listdir(backup_dir):
#             if item in _SKIP_NAMES or item.endswith(_SKIP_SUFFIXES):
#                 continue
#             src = os.path.join(backup_dir, item)
#             dst = os.path.join(pkg_dir, item)
#             if os.path.isfile(src) and not os.path.isfile(dst):
#                 shutil.copy2(src, dst)
#                 restored.append(item)
#                 logger.info(f"  Restored SPICE asset: {item} → {dst}")
#             elif os.path.isdir(src) and not os.path.isdir(dst):
#                 shutil.copytree(src, dst)
#                 restored.append(f"{item}/")
#                 logger.info(f"  Restored SPICE dir:   {item}/ → {dst}")
#         if not restored:
#             logger.debug(f"  SPICE: all assets already present in {pkg_dir}")
#         return os.path.isfile(os.path.join(pkg_dir, "spice-1.0.jar"))
#     except Exception as e:
#         logger.warning(f"SPICE offline restore failed: {e}")
#         return os.path.isfile(os.path.join(pkg_dir, "spice-1.0.jar"))


def download_all_models(offline_dir: str, blip_model_name: str) -> None:
    """Download all required models to offline_dir. Run on a machine WITH internet.

    Creates:
        offline_dir/
        ├── <blip_short_name>/       BLIP model + processor
        ├── roberta-large/           BERTScore backbone
        ├── clip-vit-base-patch32/   HF CLIP model for torchmetrics CLIPScore
        └── open_clip_ViT-B-32.bin   open_clip weights for CLIPScore

    SPICE is disabled (Stanford CoreNLP servers unreachable). Step 5 code is
    preserved as comments — see the [SPICE] comment blocks to re-enable.
    """
    os.makedirs(offline_dir, exist_ok=True)
    logger.info(f"Downloading all models to: {offline_dir}")

    # 1. BLIP model + processor
    blip_subdir = re.sub(r"[^\w\-.]", "_", blip_model_name.split("/")[-1])
    blip_dir = os.path.join(offline_dir, blip_subdir)
    if not os.path.isdir(blip_dir):
        logger.info(f"[1/5] Downloading BLIP model: {blip_model_name} ...")
        model = BlipForConditionalGeneration.from_pretrained(blip_model_name)
        processor = AutoProcessor.from_pretrained(blip_model_name)
        model.save_pretrained(blip_dir)
        processor.save_pretrained(blip_dir)
        logger.info(f"  Saved to: {blip_dir}")
        del model, processor
    else:
        logger.info(f"[1/5] BLIP already exists: {blip_dir}")

    # 2. BERTScore backbone (roberta-large)
    bert_dir = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if not os.path.isdir(bert_dir):
        logger.info(f"[2/5] Downloading BERTScore backbone: {BERTSCORE_DEFAULT_MODEL} ...")
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BERTSCORE_DEFAULT_MODEL)
        mdl = AutoModel.from_pretrained(BERTSCORE_DEFAULT_MODEL)
        tok.save_pretrained(bert_dir)
        mdl.save_pretrained(bert_dir)
        logger.info(f"  Saved to: {bert_dir}")
        del tok, mdl
    else:
        logger.info(f"[2/5] BERTScore backbone already exists: {bert_dir}")

    # 3. HF CLIP model (for torchmetrics CLIPScore)
    clip_dir = os.path.join(offline_dir, _CLIP_HF_SUBDIR)
    if not os.path.isdir(clip_dir):
        logger.info(f"[3/5] Downloading HF CLIP model: {CLIP_HF_MODEL} ...")
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained(CLIP_HF_MODEL)
        clip_proc = CLIPProcessor.from_pretrained(CLIP_HF_MODEL)
        clip_model.save_pretrained(clip_dir)
        clip_proc.save_pretrained(clip_dir)
        logger.info(f"  Saved to: {clip_dir}")
        del clip_model, clip_proc
    else:
        logger.info(f"[3/5] HF CLIP already exists: {clip_dir}")

    # 4. open_clip weights
    oc_path = os.path.join(offline_dir, _OPEN_CLIP_FILENAME)
    if not os.path.isfile(oc_path):
        logger.info(f"[4/5] Downloading open_clip {OPEN_CLIP_ARCH} ({OPEN_CLIP_PRETRAINED}) ...")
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
        logger.info(f"[4/5] open_clip weights already exist: {oc_path}")

    # [SPICE] Step 5 disabled — Stanford CoreNLP servers unreachable.
    # The entire SPICE download and backup block is preserved below as comments.
    #
    # # 5. SPICE JAR + ALL dependencies — trigger pycocoevalcap downloads, then backup
    # spice_backup_dir = os.path.join(offline_dir, _SPICE_LIB_SUBDIR)
    # pkg_dir = _get_spice_pkg_dir()
    #
    # if pkg_dir is None:
    #     logger.warning(
    #         "[5/5] pycocoevalcap not installed — skipping SPICE download. "
    #         "pip install pycocoevalcap"
    #     )
    # else:
    #     jar_in_pkg = os.path.join(pkg_dir, "spice-1.0.jar")
    #
    #     # Step 5a: ensure the SPICE JAR is present (Spice() init downloads it)
    #     if not os.path.isfile(jar_in_pkg):
    #         logger.info("[5/5] Downloading SPICE JAR (requires internet) ...")
    #         try:
    #             _spice_tmp = Spice()
    #             del _spice_tmp
    #             logger.info(f"  SPICE JAR downloaded to: {pkg_dir}")
    #         except Exception as e:
    #             logger.warning(f"  SPICE JAR download failed: {e}")
    #     else:
    #         logger.info(f"[5/5] SPICE JAR already in package dir: {jar_in_pkg}")
    #
    #     # Step 5b: check that the Stanford CoreNLP models are already cached.
    #     if os.path.isfile(jar_in_pkg):
    #         corenlp_dirs = [
    #             d for d in os.listdir(pkg_dir)
    #             if os.path.isdir(os.path.join(pkg_dir, d))
    #             and d.startswith("stanford-corenlp")
    #         ]
    #         if corenlp_dirs:
    #             logger.info(f"  Stanford CoreNLP models found in pkg_dir: {corenlp_dirs}")
    #         else:
    #             logger.warning(
    #                 "  Stanford CoreNLP models NOT found in the SPICE package dir.\n"
    #                 "  Run --check_metrics on the head node first, then re-run\n"
    #                 "  --download_models so the corenlp directory is included."
    #             )
    #
    #     # Step 5c: comprehensive backup — copy ALL non-Python items from pkg_dir
    #     if os.path.isfile(jar_in_pkg):
    #         os.makedirs(spice_backup_dir, exist_ok=True)
    #         _SKIP_SUFFIXES = (".py", ".pyc", ".pyo")
    #         _SKIP_NAMES    = {"__pycache__"}
    #         backed_up = []
    #         for item in os.listdir(pkg_dir):
    #             if item in _SKIP_NAMES or item.endswith(_SKIP_SUFFIXES):
    #                 continue
    #             src = os.path.join(pkg_dir, item)
    #             dst = os.path.join(spice_backup_dir, item)
    #             try:
    #                 if os.path.isfile(src) and not os.path.isfile(dst):
    #                     shutil.copy2(src, dst)
    #                     backed_up.append(item)
    #                 elif os.path.isdir(src) and not os.path.isdir(dst):
    #                     shutil.copytree(src, dst)
    #                     backed_up.append(f"{item}/")
    #             except Exception as e:
    #                 logger.warning(f"  Could not back up SPICE asset '{item}': {e}")
    #         if backed_up:
    #             logger.info(f"  Newly backed-up SPICE assets: {backed_up}")
    #         logger.info(f"  SPICE offline backup complete: {spice_backup_dir}")
    #     else:
    #         logger.warning("  SPICE JAR was not found. SPICE evaluation will be unavailable.")

    # Free GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("=" * 60)
    logger.info("All models downloaded. Contents:")
    for item in sorted(os.listdir(offline_dir)):
        full = os.path.join(offline_dir, item)
        if os.path.isdir(full):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, fns in os.walk(full)
                for f in fns
            )
            logger.info(f"  [DIR]  {item:40s}  ({size / 1e6:.0f} MB)")
        else:
            size = os.path.getsize(full)
            logger.info(f"  [FILE] {item:40s}  ({size / 1e6:.0f} MB)")
    logger.info("=" * 60)
    logger.info(
        "Copy this folder to your GPU cluster, then run with:\n"
        f"  --offline_models_dir {os.path.abspath(offline_dir)}"
    )


# ============================================================================
# Section 4: Configuration
# ============================================================================

def get_fine_tuning_strategy(freeze_encoder: bool) -> str:
    """Return human-readable strategy name."""
    return "DecoderOnly" if freeze_encoder else "FullFineTune"


@dataclass
class TrainConfig:
    """Single source of truth for all training parameters."""

    # Data
    train_h5: str = ""
    val_h5: str = ""
    image_key: Optional[str] = None
    caption_keys: Optional[List[str]] = None  # defaults to DEFAULT_CAPTION_COLUMNS
    max_train_items: Optional[int] = None
    max_val_items: Optional[int] = None

    # Model
    model_name: str = BLIP_DEFAULT_MODEL
    resume_from: Optional[str] = None

    h5_in_memory: bool = False

    # Offline models
    offline_models_dir: str = "./offline_models"

    # Fine-tuning strategy
    # freeze_encoder=False → Full Fine-Tuning (ViT + BERT decoder both trained)
    # freeze_encoder=True  → Decoder-Only (ViT frozen, only BERT decoder trained)
    freeze_encoder: bool = False

    # Hyperparameters
    # NOTE: lr=5e-5 is recommended for Full Fine-Tuning; DecoderOnly can tolerate
    # slightly higher LR but 5e-5 is a safe default for both strategies.
    epochs: int = 3
    batch_size: int = 32
    num_workers: int = 8
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    max_text_len: int = 64
    resize: Optional[int] = None

    # Generation
    gen_max_new_tokens: int = 32
    gen_num_beams: int = 3

    # Misc
    seed: int = 42
    use_compile: bool = False
    no_amp: bool = False
    log_every: int = 20
    conditional_prompt: Optional[str] = None

    # Metrics check mode
    # --check_metrics: skip training, run the full metric pipeline on a small
    # val subset, print a PASS/FAIL/SKIP report, then exit.  No train_h5 needed.
    check_metrics: bool = False
    check_n_samples: int = 64  # number of val samples to generate+score

    # Train-only mode: skip evaluation after every epoch.  val_h5 not required.
    train_only: bool = False

    # Eval-only mode: load a checkpoint and run full evaluation on val_h5.
    # Saves eval_results.json next to the checkpoint file.  No train_h5 needed.
    eval_only: bool = False
    checkpoint: Optional[str] = None  # path to .pt checkpoint for --eval_only

    # Derived (populated by build_config)
    strategy: str = ""
    run_dir: str = ""
    model_short_name: str = ""
    timestamp: str = ""

    # Resolved model paths (populated by build_config)
    model_paths: Optional[OfflineModelPaths] = None


def build_config(args: argparse.Namespace) -> TrainConfig:
    """Build TrainConfig from CLI args and create the run directory."""
    known = set(TrainConfig.__dataclass_fields__)
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in known})

    cfg.strategy = get_fine_tuning_strategy(cfg.freeze_encoder)
    cfg.model_short_name = re.sub(r"[^\w\-.]", "_", cfg.model_name.split("/")[-1])
    cfg.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.run_dir = os.path.abspath(
        f"{cfg.model_short_name}_{cfg.strategy}_{cfg.timestamp}"
    )
    os.makedirs(cfg.run_dir, exist_ok=True)

    logger.info("Resolving model paths ...")
    cfg.model_paths = resolve_model_paths(cfg.offline_models_dir, cfg.model_name)

    return cfg


# ============================================================================
# Section 5: Distributed Utilities
# ============================================================================

def init_distributed() -> None:
    """Initialize DDP if torchrun env vars are present; no-op otherwise."""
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
    """Broadcast a small Python object from src to all ranks."""
    if not _is_dist():
        return obj
    container = [obj]
    dist.broadcast_object_list(container, src=src)
    return container[0]


def _gather_dicts(
        preds: Dict[int, str], gts: Dict[int, List[str]]
) -> Tuple[Dict[int, str], Dict[int, List[str]]]:
    """Gather prediction/ground-truth dicts from all DDP ranks."""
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
# Section 6: Data — HDF5 Dataset, Image Decoding, Collation
# ============================================================================

_IMG_KEYS = ["images", "image", "inputimage", "input_image", "img", "imgs", "x", "pixel_values"]

# The 6 metadata columns to concatenate into a single caption string
DEFAULT_CAPTION_COLUMNS = [
    "input_category",
    "input_subcategory",
    "input_gender",
    "input_department",
    "input_composition",
    "input_description",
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
    """Auto-detect image key and validate caption column keys in the HDF5 file."""
    with h5py.File(path, "r") as f:
        ik = img_key or _find_key(f, _IMG_KEYS)
        if ik is None:
            raise KeyError(
                f"Cannot detect image key in '{path}'. Found: {list(f.keys())}. "
                "Use --image_key."
            )

        cks = caption_keys if caption_keys else DEFAULT_CAPTION_COLUMNS

        available = set(f.keys())
        missing = [k for k in cks if k not in available]
        if missing:
            raise KeyError(
                f"Caption columns {missing} not found in '{path}'. "
                f"Available keys: {sorted(available)}. "
                "Use --caption_keys to specify correct column names."
            )

    logger.info(f"HDF5 '{path}': image_key='{ik}', caption_keys={cks}")
    return ik, cks


def build_caption_string(fields: Dict[str, str]) -> str:
    """Concatenate metadata fields into a single fashion caption string.

    Format: "category: X, subcategory: Y, gender: Z, department: W,
             composition: C, description: D"
    Empty/missing fields are skipped.

    Used both during training (ground-truth labels) and evaluation
    (reference captions) to guarantee consistency.
    """
    parts = []
    label_map = {
        "input_category": "category",
        "input_subcategory": "subcategory",
        "input_gender": "gender",
        "input_department": "department",
        "input_composition": "composition",
        "input_description": "description",
    }
    for col, val in fields.items():
        val = val.strip()
        if val:
            label = label_map.get(col, col.replace("input_", ""))
            parts.append(f"{label}: {val}")
    return ", ".join(parts) if parts else ""


def decode_image(img_arr) -> Image.Image:
    """Decode numpy array / bytes into PIL RGB image.

    Fast path priority:
      1. bytes / bytearray  → JPEG/PNG compressed, fastest via BytesIO
      2. 1-D uint8 ndarray  → compressed bytes stored as numpy, BytesIO decode
      3. 3-D CHW uint8      → raw pixel CHW → transpose to HWC, direct fromarray
      4. 3-D HWC uint8      → raw pixel HWC, direct fromarray (zero-copy)
      5. Fallback            → BytesIO on raw tobytes()
    """
    if isinstance(img_arr, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_arr)).convert("RGB")

    a = np.asarray(img_arr)

    if a.ndim == 1 and a.dtype == np.uint8:
        return Image.open(io.BytesIO(a.tobytes())).convert("RGB")

    if a.ndim == 3:
        if a.shape[0] == 3 and a.shape[2] != 3:
            a = np.ascontiguousarray(a.transpose(1, 2, 0))
        if a.dtype != np.uint8:
            if a.max() <= 1.0:
                a = (a * 255.0).astype(np.uint8)
            else:
                a = a.astype(np.uint8)
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        return Image.fromarray(a, mode="RGB")

    return Image.open(io.BytesIO(a.tobytes())).convert("RGB")


def _decode_text(arr) -> str:
    """Robust string extraction from HDF5 text datasets."""
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="replace")
    if isinstance(arr, np.ndarray) and arr.dtype.kind in ("S", "O", "U"):
        # size==1 handles both 0-d arrays (shape=()) and 1-element 1-D arrays
        # (shape=(1,)) — the latter is what FashionGen HDF5 returns per-sample
        if arr.size == 1:
            return _decode_text(arr.flat[0])
    return str(arr) if not isinstance(arr, str) else arr


class H5CaptionDataset(Dataset):
    """HDF5 dataset for fashion image-caption pairs."""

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
        return {
            "id": int(idx),
            "image": self._img[idx],
            "caption": caption,
        }


@dataclass
class BLIPCollator:
    """Collates raw dataset items into BLIP-ready batches."""
    processor: Any
    max_text_len: int = 64
    resize: Optional[int] = None
    conditional_prompt: Optional[str] = None

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        ids = [b["id"] for b in batch]
        captions = [b["caption"] for b in batch]
        images = []
        for b in batch:
            img = decode_image(b["image"])
            if self.resize:
                img = img.resize((self.resize, self.resize), resample=Image.BICUBIC)
            images.append(img)

        proc = self.processor(
            images=images, text=captions,
            return_tensors="pt", padding=True, truncation=True,
            max_length=self.max_text_len,
        )
        labels = self.processor.tokenizer(
            captions, return_tensors="pt", padding=True, truncation=True,
            max_length=self.max_text_len,
        )["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        proc["labels"] = labels
        proc["sample_ids"] = torch.tensor(ids, dtype=torch.long)
        proc["raw_captions"] = captions
        return proc


# ============================================================================
# Section 7: Metrics — BLEU, METEOR, ROUGE_L, CIDEr, SPICE, BERTScore, CLIPScore
# ============================================================================

class MetricComputer:
    """Computes all captioning metrics using LOCAL model paths (fully offline).

    Metrics computed:
        BLEU-1 / BLEU-2 / BLEU-3 / BLEU-4
        METEOR
        ROUGE_L
        CIDEr
        SPICE  (requires Java 1.8+; skipped gracefully if Java not found)
        BERTScore P / R / F1  (roberta-large)
        CLIPScore

    Each metric group is isolated so one failure does not block the others.
    """

    def __init__(self, model_paths: OfflineModelPaths, device: str = "cuda"):
        self.device = device
        self.paths = model_paths
        self._log_availability()

    def _log_availability(self):
        # [SPICE] java_ok removed — SPICE disabled
        info = {
            "BLEU/METEOR/ROUGE_L/CIDEr": _PYCOCO_AVAILABLE,
            # [SPICE] "SPICE (needs Java 1.8+)": ... — disabled (Stanford CoreNLP unreachable)
            "BERTScore": _BERTSCORE_AVAILABLE,
            "CLIPScore": f"{_CLIPSCORE_BACKEND}" if _CLIPSCORE_AVAILABLE else False,
        }
        for name, avail in info.items():
            tag = str(avail) if avail else "UNAVAILABLE"
            logger.info(f"  Metric [{name}]: {tag}")

    # ----- pycocoevalcap: BLEU, METEOR, ROUGE_L, CIDEr -----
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
            (Meteor(), "METEOR"),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr"),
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

    # [SPICE] _spice() method disabled — Stanford CoreNLP servers unreachable.
    # Preserved as comments; uncomment all [SPICE] sections to restore.
    #
    # def _spice(self, gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
    #     """Compute SPICE score."""
    #     if not _SPICE_AVAILABLE:
    #         return {"SPICE": None, "_spice_note": "pycocoevalcap not installed"}
    #     if not _check_java():
    #         return {
    #             "SPICE": None,
    #             "_spice_note": "Java not found on PATH. Install Java 1.8+ for SPICE.",
    #         }
    #     offline_dir = (
    #         os.path.dirname(self.paths.spice_lib_dir)
    #         if self.paths.spice_lib_dir
    #         else ""
    #     )
    #     jar_ready = _ensure_spice_offline(offline_dir)
    #     if not jar_ready:
    #         return {
    #             "SPICE": None,
    #             "_spice_note": (
    #                 "SPICE JAR not found. Run --download_models on a machine with "
    #                 "internet to pre-download the JAR."
    #             ),
    #         }
    #     ids = sorted(gts.keys())
    #     gts_d = {i: [{"caption": c} for c in gts[i]] for i in ids}
    #     res_d = {i: [{"caption": preds[i]}] for i in ids}
    #     try:
    #         tok = PTBTokenizer()
    #         gts_t, res_t = tok.tokenize(gts_d), tok.tokenize(res_d)
    #         score, _ = Spice().compute_score(gts_t, res_t)
    #         val = round(float(score), 6)
    #         logger.info(f"    SPICE = {val:.4f}")
    #         return {"SPICE": val}
    #     except Exception as e:
    #         logger.error(f"SPICE failed: {e}", exc_info=True)
    #         return {"SPICE": None, "_spice_error": str(e)}

    # ----- BERTScore (local roberta-large — no HF downloads) -----
    def _bertscore(self, gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
        if not _BERTSCORE_AVAILABLE:
            return {
                "BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                "_bertscore_note": "pip install bert-score",
            }
        ids = sorted(gts.keys())
        cands = [preds[i] for i in ids]
        refs = [gts[i][0] for i in ids]
        model_path = self.paths.bertscore_dir

        logger.info(f"    BERTScore using: {model_path}")
        try:
            # num_layers=17 is the optimal scoring layer for roberta-large (24 total).
            # rescale_with_baseline=False avoids any network call for baseline files.
            P, R, F1 = bert_score_fn(
                cands, refs,
                model_type=model_path,
                num_layers=17,
                lang="en",
                device=self.device,
                verbose=False,
                batch_size=64,
                rescale_with_baseline=False,  # no internet call
                idf=False,
            )
            p_val  = round(float(P.mean().item()),  6)
            r_val  = round(float(R.mean().item()),  6)
            f1_val = round(float(F1.mean().item()), 6)
            logger.info(f"    BERTScore  P={p_val:.4f}  R={r_val:.4f}  F1={f1_val:.4f}")
            return {"BERTScore_P": p_val, "BERTScore_R": r_val, "BERTScore_F1": f1_val}
        except Exception as e:
            logger.error(f"BERTScore failed: {e}", exc_info=True)
            return {
                "BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                "_bertscore_error": str(e),
            }

    # ----- CLIPScore (uses local model paths — no HF downloads) -----
    def _clipscore(
            self, preds: Dict[int, str], images: Optional[Dict[int, Image.Image]]
    ) -> Dict[str, Any]:
        if not _CLIPSCORE_AVAILABLE:
            return {
                "CLIPScore": None,
                "_clipscore_note": "pip install torchmetrics open_clip_torch",
            }
        if not images:
            return {"CLIPScore": None, "_clipscore_note": "No images provided"}
        ids = sorted(preds.keys())

        # --- torchmetrics backend (uses local HF CLIP dir) ---
        if _CLIPSCORE_BACKEND == "torchmetrics":
            try:
                import torchvision.transforms as T
                clip_path = self.paths.clip_hf_dir
                logger.info(f"    CLIPScore (torchmetrics) model_name_or_path: {clip_path}")
                metric = _TorchCLIPScore(model_name_or_path=clip_path).to(self.device)
                transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
                bs = 32
                for start in range(0, len(ids), bs):
                    batch_ids = ids[start:start + bs]
                    imgs_t, txts = [], []
                    for sid in batch_ids:
                        if sid in images:
                            t = (transform(images[sid]) * 255).to(torch.uint8)
                            imgs_t.append(t)
                            txts.append(preds[sid])
                    if imgs_t:
                        metric.update(torch.stack(imgs_t).to(self.device), txts)
                return {"CLIPScore": round(float(metric.compute().item()), 6)}
            except Exception as e:
                logger.warning(f"torchmetrics CLIPScore failed, trying open_clip: {e}")

        # --- open_clip backend (loads state_dict from local .bin file) ---
        try:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(
                OPEN_CLIP_ARCH, pretrained=""  # empty = no download
            )
            weights_path = self.paths.open_clip_weights
            if weights_path and os.path.isfile(weights_path):
                logger.info(f"    CLIPScore (open_clip) loading weights: {weights_path}")
                state_dict = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state_dict, strict=True)
            else:
                logger.warning(
                    "    open_clip local weights not found, attempting online download ..."
                )
                model, _, preprocess = open_clip.create_model_and_transforms(
                    OPEN_CLIP_ARCH, pretrained=OPEN_CLIP_PRETRAINED
                )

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
                    sim = (img_f @ txt_f.T).squeeze().item()
                    scores.append(max(100.0 * sim, 0.0))
            if scores:
                return {"CLIPScore": round(sum(scores) / len(scores), 6)}
            return {"CLIPScore": None}
        except Exception as e:
            logger.error(f"CLIPScore failed: {e}")
            return {"CLIPScore": None, "_clipscore_error": str(e)}

    # ----- Master evaluation -----
    def compute_all(
            self,
            gts: Dict[int, List[str]],
            preds: Dict[int, str],
            images: Optional[Dict[int, Image.Image]] = None,
    ) -> Dict[str, Any]:
        """Run all metrics and return a unified dict.

        Metrics computed (each isolated so one failure does not block others):
            BLEU_1, BLEU_2, BLEU_3, BLEU_4
            METEOR, ROUGE_L, CIDEr
            BERTScore_P, BERTScore_R, BERTScore_F1
            CLIPScore
            [SPICE disabled — Stanford CoreNLP servers unreachable]
        """
        logger.info(f"Computing metrics on {len(preds)} samples ...")
        result: Dict[str, Any] = {"num_samples": len(preds)}

        logger.info("  -> BLEU / METEOR / ROUGE_L / CIDEr")
        result.update(self._pycoco(gts, preds))

        # [SPICE] disabled — Stanford CoreNLP servers unreachable
        # logger.info("  -> SPICE")
        # result.update(self._spice(gts, preds))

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
# Section 8: Training Engine
# ============================================================================

class TrainingEngine:
    """Orchestrates data loading, training, evaluation, and checkpointing.

    All model loading uses resolved local paths from OfflineModelPaths —
    no internet access required after --download_models has been run.
    """

    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            gpu_name = torch.cuda.get_device_name(self.device)
            gpu_mem  = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            logger.info(f"GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")

        self._set_seed(self.cfg.seed + _rank())

        self.metrics_log: Dict[str, Any] = {
            "model_name": self.cfg.model_name,
            "fine_tuning_strategy": self.cfg.strategy,
            "freeze_encoder": self.cfg.freeze_encoder,
            "epochs": {},
        }

        self.processor = None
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

    # ---- helpers ----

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
        """Atomic JSON write: write to .tmp then os.replace to prevent corruption."""
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: (
                o.item()              if isinstance(o, np.generic) else
                o.tolist()            if isinstance(o, np.ndarray) else
                o.detach().cpu().tolist() if torch.is_tensor(o) else
                str(o)
            ))
        os.replace(tmp, path)

    # ---- setup ----

    def _detect_keys(self) -> Tuple[str, List[str]]:
        if _is_main():
            if not self.cfg.train_h5:
                # val-only path (eval_only mode): detect keys from val_h5 alone
                keys = detect_h5_keys(
                    self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys
                )
            elif not self.cfg.val_h5:
                # train-only path: detect keys from train_h5 alone
                keys = detect_h5_keys(
                    self.cfg.train_h5, self.cfg.image_key, self.cfg.caption_keys
                )
            else:
                ik_t, cks_t = detect_h5_keys(
                    self.cfg.train_h5, self.cfg.image_key, self.cfg.caption_keys
                )
                ik_v, cks_v = detect_h5_keys(
                    self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys
                )
                if ik_t != ik_v or cks_t != cks_v:
                    raise KeyError(
                        f"Train keys ({ik_t},{cks_t}) != Val keys ({ik_v},{cks_v}). "
                        "Use --image_key / --caption_keys."
                    )
                keys = (ik_t, cks_t)
        else:
            keys = None
        return _broadcast_obj(keys)

    def _build_dataloaders(self, imgk: str, capks: List[str]):
        train_ds = H5CaptionDataset(
            self.cfg.train_h5, imgk, capks, self.cfg.max_train_items,
            in_memory=self.cfg.h5_in_memory,
        )
        if not self.cfg.train_only:
            val_ds = H5CaptionDataset(
                self.cfg.val_h5, imgk, capks, self.cfg.max_val_items,
                in_memory=self.cfg.h5_in_memory,
            )

        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP processor from: {blip_path}")
        self.processor = AutoProcessor.from_pretrained(blip_path)
        # Left-padding is required for correct batched caption generation.
        # The decoder generates left-to-right, so padding must be on the left
        # so real tokens are always flush against the generation start position.
        # Training is unaffected — pad tokens are masked to -100 regardless.
        self.processor.tokenizer.padding_side = "left"

        collator = BLIPCollator(
            processor=self.processor,
            max_text_len=self.cfg.max_text_len,
            resize=self.cfg.resize,
            conditional_prompt=self.cfg.conditional_prompt,
        )

        self.train_sampler = DistributedSampler(train_ds, shuffle=True) if _is_dist() else None
        mp_ctx = "fork" if sys.platform == "linux" else None

        wk = dict(
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            persistent_workers=(self.cfg.num_workers > 0),
            prefetch_factor=4 if self.cfg.num_workers > 0 else None,
            multiprocessing_context=mp_ctx if self.cfg.num_workers > 0 else None,
            collate_fn=collator,
        )
        self.train_loader = DataLoader(
            train_ds, batch_size=self.cfg.batch_size,
            sampler=self.train_sampler, shuffle=(self.train_sampler is None),
            drop_last=True, **wk,
        )

        if not self.cfg.train_only:
            self.val_sampler = DistributedSampler(val_ds, shuffle=False) if _is_dist() else None
            val_batch = self.cfg.batch_size * 2
            self.val_loader = DataLoader(
                val_ds, batch_size=val_batch,
                sampler=self.val_sampler, shuffle=False, drop_last=False, **wk,
            )
            logger.info(
                f"Dataloaders ready — "
                f"train: {len(self.train_loader)} batches (bs={self.cfg.batch_size}), "
                f"val: {len(self.val_loader)} batches (bs={val_batch}), "
                f"workers={self.cfg.num_workers}, prefetch=4, mp_ctx={mp_ctx}"
            )
        else:
            self.val_sampler  = None
            self.val_loader   = None
            logger.info(
                f"Dataloaders ready (train-only) — "
                f"train: {len(self.train_loader)} batches (bs={self.cfg.batch_size}), "
                f"workers={self.cfg.num_workers}, prefetch=4, mp_ctx={mp_ctx}"
            )

    def _build_model(self):
        """Load BLIP model and apply fine-tuning strategy.

        Full Fine-Tuning (freeze_encoder=False):
            All parameters (ViT encoder + BERT decoder) are trainable.

        Decoder-Only Fine-Tuning (freeze_encoder=True):
            ViT vision_model parameters are frozen.
            Only BERT text_decoder parameters are updated.
            The visual projection layer (vision_proj / visual_projection) is
            also frozen so the feature space stays unchanged.
        """
        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP model from: {blip_path}")
        t0 = time.time()
        self.model = BlipForConditionalGeneration.from_pretrained(blip_path)

        if self.cfg.freeze_encoder:
            # Freeze the entire ViT vision encoder
            frozen_params = 0
            for name, param in self.model.named_parameters():
                # vision_model covers all ViT blocks; also freeze visual projection
                if name.startswith("vision_model") or name.startswith("visual_projection"):
                    param.requires_grad = False
                    frozen_params += param.numel()
            logger.info(
                f"  Decoder-Only strategy: ViT encoder frozen "
                f"({frozen_params:,} parameters frozen)."
            )
        else:
            logger.info("  Full Fine-Tuning strategy: all parameters trainable.")

        self.model.to(self.device)
        load_time = time.time() - t0

        total     = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        frozen    = total - trainable
        logger.info(
            f"  Model loaded in {load_time:.1f}s  |  "
            f"Parameters: {total:,} total  "
            f"{trainable:,} trainable ({100 * trainable / total:.1f}%)  "
            f"{frozen:,} frozen ({100 * frozen / total:.1f}%)"
        )

        if _is_dist():
            # find_unused_parameters=True for Decoder-Only because frozen ViT params
            # do not produce gradients; False for Full Fine-Tuning (all params used).
            find_unused = self.cfg.freeze_encoder
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[_local_rank()],
                output_device=_local_rank(),
                broadcast_buffers=False,
                find_unused_parameters=find_unused,
            )
            logger.info(
                f"Wrapped with DistributedDataParallel "
                f"(find_unused_parameters={find_unused})."
            )

        if self.cfg.use_compile and self.device.type == "cuda":
            try:
                self.model = torch.compile(self.model, mode="max-autotune")
                logger.info("torch.compile enabled.")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

    def _build_optimizer(self):
        # For Decoder-Only, only trainable (decoder) parameters enter the optimizer.
        trainable_params = [
            p for p in self._unwrap(self.model).parameters() if p.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        steps_per_epoch = max(1, len(self.train_loader) // max(1, self.cfg.grad_accum))
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup = int(total_steps * self.cfg.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup, total_steps)
        logger.info(
            f"AdamW  lr={self.cfg.lr}  wd={self.cfg.weight_decay}  "
            f"trainable_params={len(trainable_params):,}  |  "
            f"cosine-warmup: {warmup} warmup / {total_steps} total steps  "
            f"({self.cfg.epochs} epochs × {steps_per_epoch} steps/epoch, "
            f"grad_accum={self.cfg.grad_accum})"
        )

    def _maybe_resume(self):
        if self.cfg.resume_from and os.path.exists(self.cfg.resume_from):
            logger.info(f"Resuming from: {self.cfg.resume_from}")
            ckpt = torch.load(self.cfg.resume_from, map_location="cpu")

            ckpt_strategy = ckpt.get("strategy", "")
            if ckpt_strategy and ckpt_strategy != self.cfg.strategy:
                logger.warning(
                    f"Checkpoint strategy='{ckpt_strategy}' but current "
                    f"strategy='{self.cfg.strategy}'. Proceeding — confirm this is intentional."
                )

            self._unwrap(self.model).load_state_dict(ckpt["model"], strict=True)
            self.optimizer.load_state_dict(ckpt["optim"])
            self.scheduler.load_state_dict(ckpt["sched"])
            self.start_epoch = int(ckpt.get("epoch", 0)) + 1
            logger.info(f"Resumed — starting from epoch {self.start_epoch}")
        else:
            if self.cfg.resume_from:
                logger.warning(
                    f"resume_from='{self.cfg.resume_from}' not found — starting from scratch."
                )
            else:
                logger.info("No resume checkpoint — starting from epoch 1.")
            self.start_epoch = 1
        _barrier()

    # ---- training ----

    def _train_one_epoch(self, epoch: int) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss, n_steps = 0.0, 0
        smooth_loss = 0.0
        smooth_alpha = 0.9
        self.optimizer.zero_grad(set_to_none=True)
        amp = self.use_amp and self.device.type == "cuda"

        total_batches = len(self.train_loader)
        t_epoch_start = time.time()

        pbar = tqdm(
            self.train_loader, disable=not _is_main(),
            desc=f"Epoch {epoch}/{self.cfg.epochs} [train]",
            dynamic_ncols=True,
        )
        for it, batch in enumerate(pbar):
            batch.pop("sample_ids", None)
            batch.pop("raw_captions", None)
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device, non_blocking=True)

            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = self.model(**batch).loss / self.cfg.grad_accum
            else:
                loss = self.model(**batch).loss / self.cfg.grad_accum

            loss.backward()

            if (it + 1) % self.cfg.grad_accum == 0:
                if self.cfg.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.max_grad_norm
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
                    elapsed = time.time() - t_epoch_start
                    batches_done = it + 1
                    eta_sec = (elapsed / batches_done) * (total_batches - batches_done)
                    throughput = (
                        batches_done * self.cfg.batch_size / elapsed
                        if elapsed > 0 else 0.0
                    )
                    pbar.set_postfix(
                        loss=f"{smooth_loss:.4f}",
                        lr=f"{lr:.2e}",
                        step=n_steps,
                        samp_s=f"{throughput:.0f}",
                        eta=f"{eta_sec / 60:.1f}m",
                    )
                    logger.debug(
                        f"  step={n_steps}  loss={step_loss:.4f}  "
                        f"smooth={smooth_loss:.4f}  lr={lr:.2e}  "
                        f"throughput={throughput:.0f} samp/s  eta={eta_sec / 60:.1f}min"
                    )

        avg = total_loss / max(n_steps, 1)
        elapsed_min = (time.time() - t_epoch_start) / 60
        logger.info(
            f"Epoch {epoch} train done — "
            f"avg_loss={avg:.4f}  steps={n_steps}  time={elapsed_min:.1f}min"
        )
        return avg

    # ---- evaluation ----

    @torch.inference_mode()
    def _generate_captions(
            self,
    ) -> Tuple[Dict[int, str], Dict[int, List[str]], Dict[int, Image.Image]]:
        """Generate captions on val set. Also returns decoded images for CLIPScore."""
        self.model.eval()
        preds, gts, imgs = {}, {}, {}
        amp = self.use_amp and self.device.type == "cuda"

        # ImageNet de-norm constants used by BLIP processor
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        std  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

        t_gen_start = time.time()
        for batch in tqdm(
            self.val_loader, disable=not _is_main(),
            desc="Generating", dynamic_ncols=True,
        ):
            sids = batch.pop("sample_ids").tolist()
            caps = batch.pop("raw_captions")
            pv   = batch.get("pixel_values")  # (B, C, H, W) — kept for CLIPScore

            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device, non_blocking=True)

            gen_kw = dict(
                max_new_tokens=self.cfg.gen_max_new_tokens,
                num_beams=self.cfg.gen_num_beams,
            )
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_ids = self._unwrap(self.model).generate(**batch, **gen_kw)
            else:
                out_ids = self._unwrap(self.model).generate(**batch, **gen_kw)

            texts = self.processor.batch_decode(out_ids, skip_special_tokens=True)

            for i, sid in enumerate(sids):
                preds[int(sid)] = texts[i].strip()
                gts[int(sid)]   = [caps[i]]
                # Only rank 0 decodes PIL images — only it calls compute_all().
                # Other ranks skip this to avoid holding 3/4 of the image data
                # as dead weight in system RAM.
                if _is_main() and pv is not None:
                    t   = pv[i].cpu() * std + mean
                    arr = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    imgs[int(sid)] = Image.fromarray(arr)

        gen_time = time.time() - t_gen_start
        if _is_main() and preds:
            avg_len = sum(len(v.split()) for v in preds.values()) / len(preds)
            logger.info(
                f"  Caption generation done — {len(preds)} samples  "
                f"time={gen_time:.1f}s  avg_caption_len={avg_len:.1f} words"
            )
            sample_ids = random.sample(sorted(preds), min(3, len(preds)))
            for sid in sample_ids:
                logger.info(f"    [id={sid}] pred: {preds[sid]!r}")
                logger.info(f"           gt  : {gts[sid][0]!r}")

        return preds, gts, imgs

    def _evaluate(self, epoch: int) -> Dict[str, Any]:
        logger.info(f"Epoch {epoch} — starting evaluation ...")
        t0 = time.time()
        preds, gts, imgs = self._generate_captions()
        _barrier()
        preds_all, gts_all = _gather_dicts(preds, gts)
        gather_time = time.time() - t0

        # Free per-rank local dicts — no longer needed after the gather.
        del preds, gts

        if not _is_main():
            # Non-rank-0 ranks: drop gathered dicts and any images immediately.
            # All metric computation is done exclusively on rank 0 to avoid
            # loading BERTScore / CLIPScore models on every GPU.
            del preds_all, gts_all, imgs
            gc.collect()
            return {}

        # ---- rank 0 only from here ----
        logger.info(
            f"  Gathered {len(preds_all)} predictions across all ranks "
            f"in {gather_time:.1f}s"
        )

        # Release VRAM used by caption generation (KV-cache, generation buffers)
        # before loading metric models (roberta-large ~1.4 GB + CLIP ~600 MB).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = self.metric_computer.compute_all(gts_all, preds_all, images=imgs)

        # Eagerly free large dicts and images after metric computation.
        del preds_all, gts_all, imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return metrics

    # ---- checkpoint / metrics save ----

    def _save_checkpoint(self, epoch: int):
        """Save model + optimizer + scheduler state. Atomic write via tmp file."""
        path = os.path.join(self.cfg.run_dir, f"ckpt_epoch{epoch}.pt")
        if _is_main():
            tmp_path = path + ".tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "strategy": self.cfg.strategy,
                    "freeze_encoder": self.cfg.freeze_encoder,
                    "model": self._unwrap(self.model).state_dict(),
                    "optim": self.optimizer.state_dict(),
                    "sched": self.scheduler.state_dict(),
                },
                tmp_path,
            )
            os.replace(tmp_path, path)
            logger.info(f"Checkpoint saved: {path}")
        _barrier()

    def _save_metrics(self):
        """Atomically write metrics.json. Safe to call after every epoch."""
        if _is_main():
            path = os.path.join(self.cfg.run_dir, "metrics.json")
            self._json_write(path, self.metrics_log)
            logger.info(f"Metrics JSON updated: {path}")

    # ---- metrics check mode ----

    def run_metrics_check(self) -> bool:
        """Verify all metric tools work correctly — no training involved.

        Loads the BLIP model, generates captions for a small val subset
        (--check_n_samples, default 64), runs the full metric pipeline, and
        prints a PASS / FAIL report for every metric.

        SPICE is disabled (Stanford CoreNLP servers unreachable) — its entry
        is commented out of the CHECKS list.

        Returns True if no hard failures, False otherwise.
        Saves results to <run_dir>/metrics_check.json.

        Typical runtime: under 3 minutes for 64 samples on a single GPU.
        """
        n = self.cfg.check_n_samples

        logger.info("=" * 65)
        logger.info("MODE: Metrics Check  (no training)")
        logger.info(f"  Samples        : {n}")
        logger.info(f"  Val H5         : {self.cfg.val_h5}")
        logger.info(f"  Offline models : {self.cfg.offline_models_dir}")
        logger.info("=" * 65)

        # Detect HDF5 keys from val file only (no train_h5 required)
        if _is_main():
            imgk, capks = detect_h5_keys(
                self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys
            )
        else:
            imgk, capks = None, None
        imgk, capks = _broadcast_obj((imgk, capks))

        # Build a minimal val DataLoader
        val_ds = H5CaptionDataset(self.cfg.val_h5, imgk, capks, max_items=n)
        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP processor from: {blip_path}")
        self.processor = AutoProcessor.from_pretrained(blip_path)
        # Left-padding required for correct batched generation (see _build_dataloaders)
        self.processor.tokenizer.padding_side = "left"

        collator = BLIPCollator(
            processor=self.processor,
            max_text_len=self.cfg.max_text_len,
            resize=self.cfg.resize,
            conditional_prompt=self.cfg.conditional_prompt,
        )
        nw = min(self.cfg.num_workers, 4) if self.cfg.num_workers > 0 else 0
        mp_ctx = "fork" if sys.platform == "linux" else None
        self.val_loader = DataLoader(
            val_ds,
            batch_size=min(16, n),
            shuffle=False,
            drop_last=False,
            num_workers=nw,
            pin_memory=(self.device.type == "cuda"),
            prefetch_factor=2 if nw > 0 else None,
            persistent_workers=(nw > 0),
            multiprocessing_context=mp_ctx if nw > 0 else None,
            collate_fn=collator,
        )

        # Load model (inference only — no optimizer)
        self._build_model()
        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")

        # Generate captions
        logger.info(f"Generating captions for {n} samples ...")
        preds, gts, imgs = self._generate_captions()
        _barrier()
        preds, gts = _gather_dicts(preds, gts)

        if not _is_main():
            return True  # non-main ranks have nothing to report

        # Run full metric pipeline
        logger.info("Running all metrics ...")
        metrics = self.metric_computer.compute_all(gts, preds, images=imgs)

        # ---- Build PASS / FAIL / SKIP report ----
        # Each entry: (metric_key, note_keys_in_metrics_dict, is_optional)
        CHECKS = [
            ("BLEU_1",       ("_pycoco_error",),                         False),
            ("BLEU_2",       ("_pycoco_error",),                         False),
            ("BLEU_3",       ("_pycoco_error",),                         False),
            ("BLEU_4",       ("_pycoco_error",),                         False),
            ("METEOR",       ("_pycoco_error",),                         False),
            ("ROUGE_L",      ("_pycoco_error",),                         False),
            ("CIDEr",        ("_pycoco_error",),                         False),
            # [SPICE] disabled — Stanford CoreNLP servers unreachable
            # ("SPICE",        ("_spice_note",    "_spice_error"),          True),
            ("BERTScore_P",  ("_bertscore_note", "_bertscore_error"),     False),
            ("BERTScore_R",  ("_bertscore_note", "_bertscore_error"),     False),
            ("BERTScore_F1", ("_bertscore_note", "_bertscore_error"),     False),
            ("CLIPScore",    ("_clipscore_note", "_clipscore_error"),     False),
        ]

        rows = []
        hard_fail = False
        for key, note_keys, is_optional in CHECKS:
            val = metrics.get(key)
            note = next(
                (str(metrics[k]) for k in note_keys if k in metrics and metrics[k]),
                "",
            )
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

        if not hard_fail:
            logger.info("  OVERALL: PASS  — every metric is working correctly")
            # [SPICE] spice_skipped check removed — SPICE is disabled
        else:
            logger.info(
                "  OVERALL: FAIL  — fix [FAIL] items above before starting training"
            )
        logger.info("=" * 65)

        # Save results to JSON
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

        Intended for single-process use (no torchrun needed).
        Results are saved as eval_results.json in the same directory as the
        checkpoint file.

        Usage:
            python train_blip_h5.py \\
                --eval_only \\
                --checkpoint ./my_run/ckpt_epoch2.pt \\
                --val_h5 ./fashiongen_256_256_validation.h5 \\
                --offline_models_dir ./offline_models \\
                --caption_keys input_name
        """
        ckpt_path = self.cfg.checkpoint
        out_dir = os.path.dirname(os.path.abspath(ckpt_path))

        logger.info("=" * 65)
        logger.info("MODE: Eval-Only")
        logger.info(f"  checkpoint : {ckpt_path}")
        logger.info(f"  val_h5     : {self.cfg.val_h5}")
        logger.info(f"  output dir : {out_dir}")
        logger.info("=" * 65)

        # ---- detect keys & build val-only dataloader ----
        imgk, capks = detect_h5_keys(
            self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys
        )

        val_ds = H5CaptionDataset(
            self.cfg.val_h5, imgk, capks, self.cfg.max_val_items,
            in_memory=self.cfg.h5_in_memory,
        )

        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP processor from: {blip_path}")
        self.processor = AutoProcessor.from_pretrained(blip_path)
        self.processor.tokenizer.padding_side = "left"

        collator = BLIPCollator(
            processor=self.processor,
            max_text_len=self.cfg.max_text_len,
            resize=self.cfg.resize,
            conditional_prompt=self.cfg.conditional_prompt,
        )
        mp_ctx = "fork" if sys.platform == "linux" else None
        val_batch = self.cfg.batch_size * 2
        self.val_loader = DataLoader(
            val_ds,
            batch_size=val_batch,
            shuffle=False,
            drop_last=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            persistent_workers=(self.cfg.num_workers > 0),
            prefetch_factor=4 if self.cfg.num_workers > 0 else None,
            multiprocessing_context=mp_ctx if self.cfg.num_workers > 0 else None,
            collate_fn=collator,
        )
        logger.info(
            f"Val dataloader: {len(self.val_loader)} batches "
            f"(bs={val_batch}, {len(val_ds)} samples)"
        )

        # ---- load base model ----
        logger.info(f"Loading BLIP base model from: {blip_path}")
        self.model = BlipForConditionalGeneration.from_pretrained(blip_path)

        # ---- load checkpoint weights ----
        logger.info(f"Loading checkpoint weights: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        ckpt_epoch    = int(ckpt.get("epoch", -1))
        ckpt_strategy = ckpt.get("strategy", "unknown")
        ckpt_freeze   = ckpt.get("freeze_encoder", None)
        self.model.load_state_dict(ckpt["model"], strict=True)
        logger.info(
            f"  Loaded epoch={ckpt_epoch}  strategy={ckpt_strategy}  "
            f"freeze_encoder={ckpt_freeze}"
        )
        del ckpt

        self.model = self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model on device: {self.device}")

        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")

        # ---- generate captions (single process — no DDP gather needed) ----
        logger.info("Generating captions ...")
        t0 = time.time()
        preds, gts, imgs = self._generate_captions()
        gen_time = time.time() - t0
        logger.info(f"Generation done — {len(preds)} samples in {gen_time:.1f}s")

        # ---- free GPU memory before loading metric models ----
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- compute all metrics ----
        logger.info("Computing metrics ...")
        t1 = time.time()
        metrics = self.metric_computer.compute_all(gts, preds, images=imgs)
        metric_time = time.time() - t1
        logger.info(f"Metrics done in {metric_time:.1f}s")

        del preds, gts, imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- save results next to the checkpoint ----
        result = {
            "checkpoint": os.path.abspath(ckpt_path),
            "epoch": ckpt_epoch,
            "strategy": ckpt_strategy,
            "freeze_encoder": ckpt_freeze,
            "val_h5": os.path.abspath(self.cfg.val_h5),
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "gen_time_sec": round(gen_time, 2),
            "metric_time_sec": round(metric_time, 2),
            "metrics": metrics,
        }
        out_stem = (
            f"eval_epoch{ckpt_epoch}"
            if ckpt_epoch >= 0
            else "eval_results"
        )
        out_path = os.path.join(out_dir, f"{out_stem}.json")
        self._json_write(out_path, result)
        logger.info(f"Results saved to: {out_path}")

        # ---- print summary ----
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
        """Execute the full training pipeline."""
        imgk, capks = self._detect_keys()
        self._build_dataloaders(imgk, capks)
        self._build_model()
        self._build_optimizer()
        self._maybe_resume()

        self.use_amp = (not self.cfg.no_amp) and (self.device.type == "cuda")
        if self.use_amp:
            logger.info("AMP enabled (bfloat16) — training and generation use mixed precision.")
        else:
            logger.info("AMP disabled — running in full float32.")

        t_total_start = time.time()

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
                # Evaluation skipped — train_only mode.
                if _is_main():
                    train_summary = (
                        f"Epoch {epoch} summary — "
                        f"train_loss={avg_loss:.4f}  "
                        f"train={train_time / 60:.1f}min  "
                        f"(eval skipped)"
                    )
                    logger.info(train_summary)
                    self.metrics_log["epochs"][f"epoch_{epoch}"] = {
                        "train_loss": round(avg_loss, 6),
                        "train_time_sec": round(train_time, 2),
                        "eval_skipped": True,
                    }
                    self._save_metrics()
                _barrier()
                continue

            # Flush GPU allocator caches before the eval pass to reclaim VRAM
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            t1 = time.time()
            metrics = self._evaluate(epoch)
            eval_time = time.time() - t1

            if _is_main():
                vram_used_gb = (
                    torch.cuda.max_memory_allocated(self.device) / 1e9
                    if self.device.type == "cuda" else 0.0
                )
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)

                logger.info(
                    f"Epoch {epoch} summary — "
                    f"train_loss={avg_loss:.4f}  "
                    f"train={train_time / 60:.1f}min  "
                    f"eval={eval_time / 60:.1f}min  "
                    f"peak_vram={vram_used_gb:.2f}GB"
                )

                self.metrics_log["epochs"][f"epoch_{epoch}"] = {
                    "train_loss": round(avg_loss, 6),
                    "train_time_sec": round(train_time, 2),
                    "eval_time_sec": round(eval_time, 2),
                    "peak_vram_gb": round(vram_used_gb, 3),
                    "metrics": metrics,
                }
                self._save_metrics()

            _barrier()

        total_min = (time.time() - t_total_start) / 60
        logger.info(
            f"All epochs complete. Total time: {total_min:.1f} min. "
            f"Checkpoints and metrics saved to: {self.cfg.run_dir}"
        )


# ============================================================================
# Section 9: CLI Entry Point
# ============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Fine-tune BLIP for fashion image captioning (HDF5 input). "
            "Fully offline model loading for air-gapped GPU clusters."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "FINE-TUNING STRATEGIES:\n"
            "  Full Fine-Tuning (default):\n"
            "    torchrun ... train_blip_h5.py --train_h5 t.h5 --val_h5 v.h5\n"
            "                 --offline_models_dir ./offline_models\n\n"
            "  Decoder-Only Fine-Tuning (freeze ViT encoder):\n"
            "    torchrun ... train_blip_h5.py --train_h5 t.h5 --val_h5 v.h5\n"
            "                 --offline_models_dir ./offline_models --freeze_encoder\n\n"
            "OFFLINE SETUP:\n"
            "  Download first (machine WITH internet):\n"
            "    python train_blip_h5.py --download_models "
            "--offline_models_dir ./offline_models\n"
        ),
    )

    # Download mode
    ap.add_argument(
        "--download_models", action="store_true",
        help=(
            "Download all required models (BLIP, BERTScore, CLIPScore, SPICE JAR) "
            "to --offline_models_dir and exit. "
            "Run this on a machine WITH internet before transferring to the GPU cluster."
        ),
    )

    g = ap.add_argument_group("Offline Models")
    g.add_argument(
        "--offline_models_dir", type=str, default="./offline_models",
        help=(
            "Directory containing pre-downloaded models. "
            "Used both for --download_models and during training. "
            "(default: ./offline_models)"
        ),
    )

    g = ap.add_argument_group("Data")
    g.add_argument("--train_h5", type=str, default=None)
    g.add_argument("--val_h5",   type=str, default=None)
    g.add_argument("--image_key", type=str, default=None)
    g.add_argument(
        "--caption_keys", type=str, nargs="*", default=None,
        help=(
            "HDF5 column names to concatenate as caption. "
            "Default: input_category input_subcategory input_gender "
            "input_department input_composition input_description"
        ),
    )
    g.add_argument(
        "--h5_in_memory", action="store_true",
        help="Load entire HDF5 file into RAM. Recommended for multi-GPU training.",
    )
    g.add_argument("--max_train_items", type=int, default=None)
    g.add_argument("--max_val_items",   type=int, default=None)

    g = ap.add_argument_group("Model")
    g.add_argument(
        "--model_name", type=str, default=BLIP_DEFAULT_MODEL,
        help=f"BLIP model name or local path. (default: {BLIP_DEFAULT_MODEL})",
    )
    g.add_argument("--resume_from", type=str, default=None)

    g = ap.add_argument_group("Fine-Tuning Strategy")
    g.add_argument(
        "--freeze_encoder", action="store_true",
        help=(
            "Decoder-Only Fine-Tuning: freeze the ViT encoder, train only the BERT decoder. "
            "~5%% faster and lower VRAM. "
            "Omit this flag for Full Fine-Tuning (ViT + BERT decoder both trained)."
        ),
    )

    g = ap.add_argument_group("Training Hyperparameters")
    g.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs. (default: 3)",
    )
    g.add_argument(
        "--batch_size", type=int, default=32,
        help="Per-GPU batch size. (default: 32)",
    )
    g.add_argument("--num_workers",  type=int,   default=8)
    g.add_argument(
        "--lr", type=float, default=5e-5,
        help=(
            "Learning rate for AdamW. "
            "Recommended: 5e-5 for Full Fine-Tuning, 5e-5 for Decoder-Only. "
            "(default: 5e-5)"
        ),
    )
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--warmup_ratio",  type=float, default=0.03)
    g.add_argument(
        "--grad_accum", type=int, default=4,
        help="Gradient accumulation steps. (default: 4)",
    )
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--max_text_len",  type=int,   default=64)
    g.add_argument("--resize",        type=int,   default=None)

    g = ap.add_argument_group("Generation")
    g.add_argument("--gen_max_new_tokens", type=int,   default=32)
    g.add_argument("--gen_num_beams",      type=int,   default=3)

    g = ap.add_argument_group("Misc")
    g.add_argument("--seed",               type=int,  default=42)
    g.add_argument("--use_compile",        action="store_true")
    g.add_argument("--no_amp",             action="store_true")
    g.add_argument("--log_every",          type=int,  default=20)
    g.add_argument("--conditional_prompt", type=str,  default=None)

    g = ap.add_argument_group("Metrics Check")
    g.add_argument(
        "--check_metrics", "--checkmetrics", action="store_true",
        help=(
            "Run a quick offline metrics check instead of training. "
            "Loads the model, generates captions for --check_n_samples val images, "
            "runs all metrics (BLEU/METEOR/ROUGE_L/CIDEr/SPICE/BERTScore/CLIPScore), "
            "prints a PASS/FAIL/SKIP report, saves metrics_check.json, and exits. "
            "Only --val_h5 is required (no --train_h5 needed). "
            "Typical runtime: under 3 minutes."
        ),
    )
    g.add_argument(
        "--check_n_samples", type=int, default=64,
        help=(
            "Number of validation samples to use for --check_metrics. "
            "64 is enough to exercise all metrics quickly. (default: 64)"
        ),
    )

    g = ap.add_argument_group("Train-Only / Eval-Only Modes")
    g.add_argument(
        "--train_only", action="store_true",
        help=(
            "Train without running evaluation after each epoch. "
            "Saves checkpoints as normal but skips caption generation and all metrics. "
            "Only --train_h5 is required (--val_h5 not needed). "
            "Run --eval_only afterwards to score a specific checkpoint."
        ),
    )
    g.add_argument(
        "--eval_only", action="store_true",
        help=(
            "Skip training and run full evaluation on --val_h5 using a saved checkpoint. "
            "Requires --checkpoint (path to a .pt file saved by this script). "
            "Saves eval_epochN.json in the same directory as the checkpoint. "
            "Runs single-process (no torchrun needed)."
        ),
    )
    g.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to a .pt checkpoint file for --eval_only mode.",
    )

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

    # ---- mutual-exclusion guard ----
    mode_flags = [args.check_metrics, getattr(args, "train_only", False),
                  getattr(args, "eval_only", False)]
    if sum(bool(f) for f in mode_flags) > 1:
        logger.error(
            "--check_metrics, --train_only, and --eval_only are mutually exclusive."
        )
        sys.exit(1)

    # ---- Metrics check mode ----
    if args.check_metrics:
        if not args.val_h5:
            logger.error("--val_h5 is required for --check_metrics.")
            sys.exit(1)
        logger.info("=" * 70)
        logger.info("BLIP Metrics Check — Starting")
        logger.info("=" * 70)
        config = build_config(args)
        engine = TrainingEngine(config)
        passed = engine.run_metrics_check()
        sys.exit(0 if passed else 1)

    # ---- Eval-only mode ----
    if getattr(args, "eval_only", False):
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
        engine = TrainingEngine(config)
        engine.run_eval_only()
        return

    # ---- Train-only mode ----
    if getattr(args, "train_only", False):
        if not args.train_h5:
            logger.error("--train_h5 is required for --train_only.")
            sys.exit(1)
        # val_h5 is not needed in train_only mode
    else:
        # Normal training — both files required
        if not args.train_h5 or not args.val_h5:
            logger.error(
                "--train_h5 and --val_h5 are required for training. "
                "Use --train_only to train without evaluation, or "
                "--download_models to prepare offline models first."
            )
            sys.exit(1)

    init_distributed()
    setup_logging(verbose=_is_main())

    logger.info("=" * 70)
    logger.info("BLIP Fine-Tuning for Fashion Captioning — Starting")
    logger.info("=" * 70)

    config = build_config(args)

    logger.info(f"  Model              : {config.model_name}")
    logger.info(f"  Strategy           : {config.strategy}")
    logger.info(f"  Freeze encoder     : {config.freeze_encoder}")
    logger.info(f"  Epochs             : {config.epochs}")
    logger.info(f"  Batch size         : {config.batch_size} × {config.grad_accum} grad_accum")
    logger.info(f"  Learning rate      : {config.lr}")
    logger.info(f"  Eval after epochs  : {'no (--train_only)' if config.train_only else 'yes'}")
    logger.info(f"  Offline models dir : {config.offline_models_dir}")
    logger.info(f"  Output dir         : {config.run_dir}")

    engine = TrainingEngine(config)
    engine.run()

    logger.info("=" * 70)
    logger.info("BLIP Fine-Tuning — Complete")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
