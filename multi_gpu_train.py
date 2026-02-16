#!/usr/bin/env python3
"""
train_blip_h5.py — BLIP fine-tuning for image captioning from HDF5 files.

Single-file, modular, production-grade training script with:
  - Full fine-tuning (all parameters trainable)
  - Multi-GPU support via DDP
  - Comprehensive evaluation: CIDEr, METEOR, ROUGE_L, BLEU-1..4, CLIPScore, BERTScore
    (SPICE is DISABLED — requires Java + internet, incompatible with offline clusters)
  - Fully offline model loading for air-gapped GPU clusters
  - Clean output folder: <ModelName>_<Strategy>_<YYYYMMDD_HHMMSS>/
      ├── ckpt_epoch1.pt
      ├── ckpt_epoch2.pt
      ├── ckpt_epoch3.pt
      └── metrics.json   (only evaluation metrics per epoch)

Performance optimizations applied:
  - Optimized decode_image: fast-path CHW→HWC transpose, zero-copy where possible
  - prefetch_factor=4 for DataLoader workers (4 batches ready per worker)
  - Validation DataLoader uses 2× batch size (no gradients → free VRAM)
  - torch.inference_mode() on generation pass (faster than no_grad)
  - cudnn.benchmark=True for auto-tuned convolution kernels
  - multiprocessing_context='fork' on Linux for faster worker startup
  - torch.cuda.empty_cache() between train and eval phases
  - Exponentially-smoothed loss display, ETA and throughput (samp/s) in tqdm

=====================================================================
OFFLINE MODEL WORKFLOW (two-step):
=====================================================================

Step 1 — Download models (run on a machine WITH internet):

    python train_blip_h5.py --download_models \\
        --offline_models_dir ./offline_models \\
        --model_name Salesforce/blip-image-captioning-base

    This downloads into:
        offline_models/
        ├── blip-image-captioning-base/    (BLIP model + processor)
        ├── roberta-large/                 (BERTScore backbone)
        ├── clip-vit-base-patch32/         (CLIPScore — HF CLIP model)
        └── open_clip_ViT-B-32.bin         (CLIPScore — open_clip weights)

Step 2 — Train on GPU cluster (NO internet needed):

    torchrun --standalone --nproc_per_node=8 train_blip_h5.py \\
        --train_h5 train.h5 --val_h5 val.h5 \\
        --offline_models_dir ./offline_models

=====================================================================

Dependencies:
    pip install torch torchvision transformers accelerate h5py pillow numpy tqdm
    pip install pycocotools pycocoevalcap
    pip install bert-score torchmetrics open_clip_torch
    pip install pillow-simd  # optional but recommended: AVX2-accelerated image ops
"""

import argparse
import io
import json
import logging
import os
import random
import re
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

# Add to imports section around line 50
_PEFT_AVAILABLE = False
try:
    from peft import LoraConfig, get_peft_model, TaskType

    _PEFT_AVAILABLE = True
except ImportError:
    pass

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

_SPICE_AVAILABLE = False
try:
    from pycocoevalcap.spice.spice import Spice

    _SPICE_AVAILABLE = True
except ImportError:
    pass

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

# Default HuggingFace model IDs for all components
BLIP_DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"
BERTSCORE_DEFAULT_MODEL = "roberta-large"
CLIP_HF_MODEL = "openai/clip-vit-base-patch32"
OPEN_CLIP_ARCH = "ViT-B-32"
OPEN_CLIP_PRETRAINED = "openai"

# Subfolder names inside offline_models_dir
_BLIP_SUBDIR = "blip-image-captioning-base"
_BERTSCORE_SUBDIR = "roberta-large"
_CLIP_HF_SUBDIR = "clip-vit-base-patch32"
_OPEN_CLIP_FILENAME = "open_clip_ViT-B-32.bin"


@dataclass
class OfflineModelPaths:
    """Resolved local paths for all models. Populated by resolve_model_paths()."""
    blip_dir: str = ""  # BLIP model + processor
    bertscore_dir: str = ""  # roberta-large for BERTScore
    clip_hf_dir: str = ""  # HF CLIP model for torchmetrics CLIPScore
    open_clip_weights: str = ""  # .bin file for open_clip CLIPScore


def resolve_model_paths(offline_dir: str, blip_model_name: str) -> OfflineModelPaths:
    """Resolve offline model paths. Uses the offline directory if it exists,
    otherwise falls back to HuggingFace model IDs (requires internet)."""

    paths = OfflineModelPaths()

    # BLIP — use subfolder derived from model_name, or fall back to HF ID
    blip_subdir = re.sub(r"[^\w\-.]", "_", blip_model_name.split("/")[-1])
    blip_local = os.path.join(offline_dir, blip_subdir)
    if os.path.isdir(blip_local):
        paths.blip_dir = blip_local
        logger.info(f"  BLIP       : LOCAL  → {blip_local}")
    else:
        paths.blip_dir = blip_model_name
        logger.info(f"  BLIP       : ONLINE → {blip_model_name}")

    # BERTScore backbone
    bert_local = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if os.path.isdir(bert_local):
        paths.bertscore_dir = bert_local
        logger.info(f"  BERTScore  : LOCAL  → {bert_local}")
    else:
        paths.bertscore_dir = BERTSCORE_DEFAULT_MODEL
        logger.info(f"  BERTScore  : ONLINE → {BERTSCORE_DEFAULT_MODEL}")

    # CLIPScore (HF CLIP for torchmetrics)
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
        logger.info(f"  open_clip  : ONLINE (will download at runtime if needed)")

    return paths


def download_all_models(offline_dir: str, blip_model_name: str) -> None:
    """Download all required models to offline_dir. Run on a machine WITH internet.

    Creates:
        offline_dir/
        ├── <blip_short_name>/       BLIP model + processor
        ├── roberta-large/           BERTScore backbone
        ├── clip-vit-base-patch32/   HF CLIP for torchmetrics
        └── open_clip_ViT-B-32.bin  open_clip weights
    """
    os.makedirs(offline_dir, exist_ok=True)
    logger.info(f"Downloading all models to: {offline_dir}")

    # 1. BLIP model + processor
    blip_subdir = re.sub(r"[^\w\-.]", "_", blip_model_name.split("/")[-1])
    blip_dir = os.path.join(offline_dir, blip_subdir)
    if not os.path.isdir(blip_dir):
        logger.info(f"[1/4] Downloading BLIP model: {blip_model_name} ...")
        model = BlipForConditionalGeneration.from_pretrained(blip_model_name)
        processor = AutoProcessor.from_pretrained(blip_model_name)
        model.save_pretrained(blip_dir)
        processor.save_pretrained(blip_dir)
        logger.info(f"  Saved to: {blip_dir}")
        del model, processor
    else:
        logger.info(f"[1/4] BLIP already exists: {blip_dir}")

    # 2. BERTScore backbone (roberta-large)
    bert_dir = os.path.join(offline_dir, _BERTSCORE_SUBDIR)
    if not os.path.isdir(bert_dir):
        logger.info(f"[2/4] Downloading BERTScore backbone: {BERTSCORE_DEFAULT_MODEL} ...")
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BERTSCORE_DEFAULT_MODEL)
        mdl = AutoModel.from_pretrained(BERTSCORE_DEFAULT_MODEL)
        tok.save_pretrained(bert_dir)
        mdl.save_pretrained(bert_dir)
        logger.info(f"  Saved to: {bert_dir}")
        del tok, mdl
    else:
        logger.info(f"[2/4] BERTScore backbone already exists: {bert_dir}")

    # 3. HF CLIP model (for torchmetrics CLIPScore)
    clip_dir = os.path.join(offline_dir, _CLIP_HF_SUBDIR)
    if not os.path.isdir(clip_dir):
        logger.info(f"[3/4] Downloading HF CLIP model: {CLIP_HF_MODEL} ...")
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained(CLIP_HF_MODEL)
        clip_proc = CLIPProcessor.from_pretrained(CLIP_HF_MODEL)
        clip_model.save_pretrained(clip_dir)
        clip_proc.save_pretrained(clip_dir)
        logger.info(f"  Saved to: {clip_dir}")
        del clip_model, clip_proc
    else:
        logger.info(f"[3/4] HF CLIP already exists: {clip_dir}")

    # 4. open_clip weights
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

FINE_TUNING_STRATEGY = "FullFineTune"


def get_fine_tuning_strategy(use_lora: bool) -> str:
    """Return strategy name based on configuration."""
    return "LoRA" if use_lora else "FullFineTune"


@dataclass
class TrainConfig:
    """Single source of truth for all training parameters."""

    # Data
    train_h5: str = ""
    val_h5: str = ""
    image_key: Optional[str] = None
    caption_keys: Optional[List[str]] = None  # defaults to DEFAULT_CAPTION_COLUMNS if None
    max_train_items: Optional[int] = None
    max_val_items: Optional[int] = None

    # Model
    model_name: str = BLIP_DEFAULT_MODEL
    resume_from: Optional[str] = None

    h5_in_memory: bool = False

    # Offline models
    offline_models_dir: str = "./offline_models"

    # Hyperparameters
    epochs: int = 3
    batch_size: int = 32
    num_workers: int = 8
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    grad_accum: int = 1
    max_grad_norm: float = 1.0
    max_text_len: int = 64
    resize: Optional[int] = None

    # LoRA parameters (add after max_text_len)
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: Optional[List[str]] = None  # defaults to q_proj, v_proj
    lora_bias: str = "none"

    # Generation
    gen_max_new_tokens: int = 32
    gen_num_beams: int = 3

    # Misc
    seed: int = 42
    use_compile: bool = False
    no_amp: bool = False
    log_every: int = 20
    conditional_prompt: Optional[str] = None

    # Derived (populated by build_config)
    strategy: str = FINE_TUNING_STRATEGY
    run_dir: str = ""
    model_short_name: str = ""
    timestamp: str = ""

    # Resolved model paths (populated by build_config)
    model_paths: Optional[OfflineModelPaths] = None


def build_config(args: argparse.Namespace) -> TrainConfig:
    """Build TrainConfig from CLI args and create the run directory."""
    known = set(TrainConfig.__dataclass_fields__)
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in known})

    cfg.strategy = get_fine_tuning_strategy(cfg.use_lora)
    cfg.model_short_name = re.sub(r"[^\w\-.]", "_", cfg.model_name.split("/")[-1])
    cfg.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.run_dir = os.path.abspath(f"{cfg.model_short_name}_{cfg.strategy}_{cfg.timestamp}")
    os.makedirs(cfg.run_dir, exist_ok=True)

    # Resolve offline model paths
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
    """Auto-detect image key and validate caption column keys in the HDF5 file.

    Returns (image_key, list_of_caption_keys).
    """
    with h5py.File(path, "r") as f:
        ik = img_key or _find_key(f, _IMG_KEYS)
        if ik is None:
            raise KeyError(
                f"Cannot detect image key in '{path}'. Found: {list(f.keys())}. "
                "Use --image_key."
            )

        # Use provided caption_keys or fall back to defaults
        cks = caption_keys if caption_keys else DEFAULT_CAPTION_COLUMNS

        # Validate all caption columns exist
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
    """Concatenate metadata fields into a single caption string.

    Format: "category: X, subcategory: Y, gender: Z, department: W, composition: C, description: D"
    Empty/missing fields are skipped.

    This function is used BOTH during training (ground truth) and evaluation
    (to build the reference string), ensuring consistency.
    """
    parts = []
    # Map column names to readable labels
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
    # Fast path 1: already raw Python bytes (e.g., h5py variable-length bytes)
    if isinstance(img_arr, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_arr)).convert("RGB")

    a = np.asarray(img_arr)

    # Fast path 2: 1-D array — compressed bytes (JPEG/PNG) stored as numpy
    if a.ndim == 1 and a.dtype == np.uint8:
        return Image.open(io.BytesIO(a.tobytes())).convert("RGB")

    # Fast paths 3 & 4: raw pixel array
    if a.ndim == 3:
        # CHW → HWC (transcontiguous view, avoids copy when possible)
        if a.shape[0] == 3 and a.shape[2] != 3:
            a = np.ascontiguousarray(a.transpose(1, 2, 0))
        # Normalize float → uint8 only if necessary
        if a.dtype != np.uint8:
            if a.max() <= 1.0:
                a = (a * 255.0).astype(np.uint8)
            else:
                a = a.astype(np.uint8)
        # Expand single-channel to RGB
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        return Image.fromarray(a, mode="RGB")

    # Fallback: try BytesIO on raw bytes
    return Image.open(io.BytesIO(a.tobytes())).convert("RGB")


def _decode_text(arr) -> str:
    """Robust string extraction from HDF5 text datasets."""
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="replace")
    if isinstance(arr, np.ndarray) and arr.dtype.kind in ("S", "O", "U"):
        if arr.shape == ():
            return _decode_text(arr.item())
    return str(arr) if not isinstance(arr, str) else arr


class H5CaptionDataset(Dataset):
    """Simple HDF5 dataset. Optimized for /dev/shm (Shared Memory)."""

    def __init__(self, h5_path: str, image_key: str, caption_keys: List[str],
                 max_items: Optional[int] = None, in_memory: bool = False):
        self.h5_path = h5_path
        self.image_key = image_key
        self.caption_keys = caption_keys

        # Open briefly to get length
        with h5py.File(h5_path, "r") as f:
            n = f[image_key].shape[0]
            for ck in caption_keys:
                n = min(n, f[ck].shape[0])
        self._len = min(n, max_items) if max_items else n

        self._h5 = None
        self._img = None
        self._cap_datasets: Dict[str, Any] = {}
        logger.info(f"Dataset '{h5_path}': {self._len} samples. Location: Shared Memory (/dev/shm)")

    def __len__(self) -> int:
        return self._len

    def _open(self):
        if self._h5 is None:
            # swmr=True allows concurrent reads from multiple workers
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
    """Computes all captioning metrics using LOCAL model paths (offline-safe).

    Each metric group is isolated so one failure does not block the others.
    """

    def __init__(self, model_paths: OfflineModelPaths, device: str = "cuda"):
        self.device = device
        self.paths = model_paths
        self._log_availability()

    def _log_availability(self):
        info = {
            "BLEU/METEOR/ROUGE_L/CIDEr": _PYCOCO_AVAILABLE,
            "SPICE": _SPICE_AVAILABLE,
            "BERTScore": _BERTSCORE_AVAILABLE,
            "CLIPScore": f"{_CLIPSCORE_BACKEND}" if _CLIPSCORE_AVAILABLE else False,
        }
        for name, avail in info.items():
            tag = "available" if avail else "UNAVAILABLE"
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

    # ----- SPICE — DISABLED: requires Java + internet, incompatible with offline clusters -----
    # @staticmethod
    # def _spice(gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
    #     if not _SPICE_AVAILABLE:
    #         return {"SPICE": None, "_spice_note": "Needs pycocoevalcap + Java"}
    #     ids = sorted(gts.keys())
    #     gts_d = {i: [{"caption": c} for c in gts[i]] for i in ids}
    #     res_d = {i: [{"caption": preds[i]}] for i in ids}
    #     tok = PTBTokenizer()
    #     gts_t, res_t = tok.tokenize(gts_d), tok.tokenize(res_d)
    #     try:
    #         score, _ = Spice().compute_score(gts_t, res_t)
    #         return {"SPICE": round(float(score), 6)}
    #     except Exception as e:
    #         logger.error(f"SPICE failed (Java required): {e}")
    #         return {"SPICE": None, "_spice_error": str(e)}

    # ----- BERTScore (local roberta-large path only — no HF downloads) -----
    def _bertscore(self, gts: Dict[int, List[str]], preds: Dict[int, str]) -> Dict[str, Any]:
        if not _BERTSCORE_AVAILABLE:
            return {"BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                    "_bertscore_note": "pip install bert-score"}
        ids = sorted(gts.keys())
        cands = [preds[i] for i in ids]
        refs  = [gts[i][0] for i in ids]
        model_path = self.paths.bertscore_dir

        logger.info(f"    BERTScore using: {model_path}")
        try:
            # num_layers=17 is the optimal scoring layer for roberta-large (24 layers total).
            # rescale_with_baseline=False avoids any network call for baseline files.
            # lang="en" is a fallback; model_type takes precedence.
            P, R, F1 = bert_score_fn(
                cands, refs,
                model_type=model_path,
                num_layers=17,              # roberta-large optimal layer
                lang="en",                  # used only if model_type not recognized
                device=self.device,
                verbose=False,
                batch_size=64,
                rescale_with_baseline=False,  # prevents any internet call for baselines
                idf=False,                    # no corpus-level IDF; keeps it simple + fast
            )
            p_val  = round(float(P.mean().item()),  6)
            r_val  = round(float(R.mean().item()),  6)
            f1_val = round(float(F1.mean().item()), 6)
            logger.info(f"    BERTScore  P={p_val:.4f}  R={r_val:.4f}  F1={f1_val:.4f}")
            return {"BERTScore_P": p_val, "BERTScore_R": r_val, "BERTScore_F1": f1_val}
        except Exception as e:
            logger.error(f"BERTScore failed: {e}", exc_info=True)
            return {"BERTScore_P": None, "BERTScore_R": None, "BERTScore_F1": None,
                    "_bertscore_error": str(e)}

    # ----- CLIPScore (uses local model paths) -----
    def _clipscore(self, preds: Dict[int, str],
                   images: Optional[Dict[int, Image.Image]]) -> Dict[str, Any]:
        if not _CLIPSCORE_AVAILABLE:
            return {"CLIPScore": None, "_clipscore_note": "pip install torchmetrics open_clip_torch"}
        if not images:
            return {"CLIPScore": None, "_clipscore_note": "No images provided"}
        ids = sorted(preds.keys())

        # --- torchmetrics backend (uses local HF CLIP dir) ---
        if _CLIPSCORE_BACKEND == "torchmetrics":
            try:
                import torchvision.transforms as T
                clip_path = self.paths.clip_hf_dir
                logger.info(f"    CLIPScore (torchmetrics) model_name_or_path: {clip_path}")
                metric = _TorchCLIPScore(
                    model_name_or_path=clip_path
                ).to(self.device)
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
            # Create model architecture without downloading pretrained weights
            model, _, preprocess = open_clip.create_model_and_transforms(
                OPEN_CLIP_ARCH, pretrained=""  # empty = no download
            )
            # Load local weights
            weights_path = self.paths.open_clip_weights
            if weights_path and os.path.isfile(weights_path):
                logger.info(f"    CLIPScore (open_clip) loading weights: {weights_path}")
                state_dict = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state_dict, strict=True)
            else:
                # Fall back to online download as last resort
                logger.warning("    open_clip local weights not found, attempting online download ...")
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
        """Run every available metric and return a unified dict.
        SPICE is disabled — requires Java and internet access.
        """
        logger.info(f"Computing metrics on {len(preds)} samples ...")
        result: Dict[str, Any] = {"num_samples": len(preds)}

        logger.info("  -> BLEU / METEOR / ROUGE_L / CIDEr")
        result.update(self._pycoco(gts, preds))

        # SPICE disabled — Java + internet dependency, incompatible with offline clusters
        result["SPICE"] = None

        logger.info("  -> BERTScore")
        result.update(self._bertscore(gts, preds))

        logger.info("  -> CLIPScore")
        result.update(self._clipscore(preds, images))

        logger.info("  Metrics summary:")
        for k, v in result.items():
            if not k.startswith("_") and k != "num_samples":
                v_str = f"{v:.4f}" if isinstance(v, float) else str(v)
                logger.info(f"    {k:20s} = {v_str}")
        return result


# ============================================================================
# Section 8: Training Engine
# ============================================================================

class TrainingEngine:
    """Orchestrates data loading, training, evaluation, and checkpointing.
    All model loading uses resolved local paths from OfflineModelPaths."""

    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True   # auto-tune convolution kernels
            torch.set_float32_matmul_precision("high")
            gpu_name = torch.cuda.get_device_name(self.device)
            gpu_mem  = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            logger.info(f"GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")

        self._set_seed(self.cfg.seed + _rank())

        self.metrics_log: Dict[str, Any] = {
            "model_name": self.cfg.model_name,
            "fine_tuning_strategy": self.cfg.strategy,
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
            ik_t, cks_t = detect_h5_keys(self.cfg.train_h5, self.cfg.image_key, self.cfg.caption_keys)
            ik_v, cks_v = detect_h5_keys(self.cfg.val_h5, self.cfg.image_key, self.cfg.caption_keys)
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
        train_ds = H5CaptionDataset(self.cfg.train_h5, imgk, capks, self.cfg.max_train_items,
                                    in_memory=self.cfg.h5_in_memory)
        val_ds = H5CaptionDataset(self.cfg.val_h5, imgk, capks, self.cfg.max_val_items, in_memory=self.cfg.h5_in_memory)

        # Load processor from local path (offline-safe)
        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP processor from: {blip_path}")
        self.processor = AutoProcessor.from_pretrained(blip_path)

        collator = BLIPCollator(
            processor=self.processor, max_text_len=self.cfg.max_text_len,
            resize=self.cfg.resize, conditional_prompt=self.cfg.conditional_prompt,
        )

        self.train_sampler = DistributedSampler(train_ds, shuffle=True) if _is_dist() else None
        self.val_sampler = DistributedSampler(val_ds, shuffle=False) if _is_dist() else None

        # On Linux, 'fork' spawns workers faster and shares memory with the parent
        mp_ctx = "fork" if sys.platform == "linux" else None

        wk = dict(
            num_workers=self.cfg.num_workers, pin_memory=True,
            persistent_workers=(self.cfg.num_workers > 0),
            prefetch_factor=4 if self.cfg.num_workers > 0 else None,  # 4 batches ready per worker
            multiprocessing_context=mp_ctx if self.cfg.num_workers > 0 else None,
            collate_fn=collator,
        )
        self.train_loader = DataLoader(
            train_ds, batch_size=self.cfg.batch_size,
            sampler=self.train_sampler, shuffle=(self.train_sampler is None),
            drop_last=True, **wk,
        )
        # Validation: no gradients → VRAM is ~free → double the batch for faster eval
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

    def _build_model(self):
        # Load BLIP model from local path (offline-safe)
        blip_path = self.cfg.model_paths.blip_dir
        logger.info(f"Loading BLIP model from: {blip_path}")
        t0 = time.time()
        self.model = BlipForConditionalGeneration.from_pretrained(blip_path)

        if self.cfg.use_lora:
            if not _PEFT_AVAILABLE:
                raise ImportError(
                    "LoRA requested but peft not installed. Run: pip install peft"
                )

            # Default target modules if not specified
            target_modules = self.cfg.lora_target_modules or ["q_proj", "v_proj"]

            lora_config = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=target_modules,
                bias=self.cfg.lora_bias,
                inference_mode=False,
            )

            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()  # Shows LoRA efficiency
            logger.info(f"  LoRA applied: r={self.cfg.lora_r}, alpha={self.cfg.lora_alpha}, "
                        f"targets={target_modules}")

        self.model.to(self.device)
        load_time = time.time() - t0

        total     = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            f"  Model loaded in {load_time:.1f}s  |  "
            f"Parameters: {total:,} total  {trainable:,} trainable  "
            f"({100 * trainable / total:.1f}%)"
        )

        if _is_dist():
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[_local_rank()], output_device=_local_rank(),
                broadcast_buffers=False, find_unused_parameters=False,
            )
            logger.info("Wrapped with DistributedDataParallel.")

        if self.cfg.use_compile and self.device.type == "cuda":
            try:
                self.model = torch.compile(self.model, mode="max-autotune")
                logger.info("torch.compile enabled.")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

    def _build_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            self._unwrap(self.model).parameters(),
            lr=self.cfg.lr, weight_decay=self.cfg.weight_decay,
        )
        steps_per_epoch = max(1, len(self.train_loader) // max(1, self.cfg.grad_accum))
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup = int(total_steps * self.cfg.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup, total_steps)
        logger.info(
            f"AdamW  lr={self.cfg.lr}  wd={self.cfg.weight_decay}  |  "
            f"cosine-warmup: {warmup} warmup / {total_steps} total steps  "
            f"({self.cfg.epochs} epochs × {steps_per_epoch} steps/epoch, "
            f"grad_accum={self.cfg.grad_accum})"
        )

    def _maybe_resume(self):
        if self.cfg.resume_from and os.path.exists(self.cfg.resume_from):
            logger.info(f"Resuming from: {self.cfg.resume_from}")
            ckpt = torch.load(self.cfg.resume_from, map_location="cpu")

            ckpt_lora = ckpt.get("use_lora", False)
            if ckpt_lora != self.cfg.use_lora:
                logger.warning(
                    f"Checkpoint LoRA={ckpt_lora} but config LoRA={self.cfg.use_lora}. "
                    "This may cause loading errors."
                )

            self._unwrap(self.model).load_state_dict(ckpt["model"], strict=True)
            self.optimizer.load_state_dict(ckpt["optim"])
            self.scheduler.load_state_dict(ckpt["sched"])
            self.start_epoch = int(ckpt.get("epoch", 0)) + 1
            logger.info(f"Resumed — starting from epoch {self.start_epoch}")
        else:
            if self.cfg.resume_from:
                logger.warning(f"resume_from='{self.cfg.resume_from}' not found — starting from scratch.")
            else:
                logger.info("No resume checkpoint — starting from epoch 1.")
            self.start_epoch = 1
        _barrier()

    # ---- training ----

    def _train_one_epoch(self, epoch: int) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss, n_steps = 0.0, 0
        smooth_loss = 0.0        # exponentially smoothed loss for display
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
            t_batch_start = time.time()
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
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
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
                        eta=f"{eta_sec/60:.1f}m",
                    )
                    logger.debug(
                        f"  step={n_steps}  loss={step_loss:.4f}  "
                        f"smooth={smooth_loss:.4f}  lr={lr:.2e}  "
                        f"throughput={throughput:.0f} samp/s  eta={eta_sec/60:.1f}min"
                    )

        avg = total_loss / max(n_steps, 1)
        elapsed_min = (time.time() - t_epoch_start) / 60
        logger.info(
            f"Epoch {epoch} train done — "
            f"avg_loss={avg:.4f}  steps={n_steps}  time={elapsed_min:.1f}min"
        )
        return avg

    # ---- evaluation ----

    @torch.inference_mode()  # faster than no_grad: disables autograd engine entirely
    def _generate_captions(
            self,
    ) -> Tuple[Dict[int, str], Dict[int, List[str]], Dict[int, Image.Image]]:
        """Generate captions on val set. Also returns decoded images for CLIPScore."""
        self.model.eval()
        preds, gts, imgs = {}, {}, {}
        amp = self.use_amp and self.device.type == "cuda"

        # ImageNet de-norm constants (used by BLIP processor)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        std  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

        t_gen_start = time.time()
        for batch in tqdm(self.val_loader, disable=not _is_main(), desc="Generating", dynamic_ncols=True):
            sids = batch.pop("sample_ids").tolist()
            caps = batch.pop("raw_captions")
            pv   = batch.get("pixel_values")  # (B, C, H, W) — keep for CLIPScore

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
                if pv is not None:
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
            # Log 3 random sample predictions so you can do a quick sanity check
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
        if _is_main():
            logger.info(
                f"  Gathered {len(preds_all)} predictions across all ranks "
                f"in {gather_time:.1f}s"
            )
        metrics = {}
        if _is_main():
            metrics = self.metric_computer.compute_all(gts_all, preds_all, images=imgs)
        return metrics

    # ---- checkpoint / metrics save ----

    def _save_checkpoint(self, epoch: int):
        path = os.path.join(self.cfg.run_dir, f"ckpt_epoch{epoch}.pt")
        if _is_main():
            torch.save({
                "epoch": epoch,
                "model": self._unwrap(self.model).state_dict(),
                "optim": self.optimizer.state_dict(),
                "sched": self.scheduler.state_dict(),
                "use_lora": self.cfg.use_lora,
            }, path)
            logger.info(f"Checkpoint saved: {path}")
        _barrier()

    def _save_metrics(self):
        if _is_main():
            path = os.path.join(self.cfg.run_dir, "metrics.json")
            self._json_write(path, self.metrics_log)
            logger.info(f"Metrics JSON updated: {path}")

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
            logger.info("AMP enabled (bfloat16) — training and generation will use mixed precision.")
        else:
            logger.info("AMP disabled — running in full float32.")

        t_total_start = time.time()

        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            logger.info("=" * 60)
            logger.info(f"EPOCH {epoch} / {self.cfg.epochs}")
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

            # Flush GPU allocator caches before the eval pass to reclaim VRAM
            # freed by the optimizer states and gradient buffers.
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            t1 = time.time()
            metrics = self._evaluate(epoch)
            eval_time = time.time() - t1

            if _is_main():
                # GPU memory snapshot after each epoch (useful for OOM debugging)
                vram_used_gb = (
                    torch.cuda.max_memory_allocated(self.device) / 1e9
                    if self.device.type == "cuda" else 0.0
                )
                torch.cuda.reset_peak_memory_stats(self.device) if self.device.type == "cuda" else None

                logger.info(
                    f"Epoch {epoch} summary — "
                    f"train_loss={avg_loss:.4f}  "
                    f"train={train_time/60:.1f}min  "
                    f"eval={eval_time/60:.1f}min  "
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
        logger.info(f"All epochs complete. Total time: {total_min:.1f} min. Checkpoints and metrics saved.")


# ============================================================================
# Section 9: CLI Entry Point
# ============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Fine-tune BLIP for image captioning (HDF5). Supports fully offline model loading.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "OFFLINE WORKFLOW:\n"
            "  1. Download:  python train_blip_h5.py --download_models --offline_models_dir ./offline_models\n"
            "  2. Train:     torchrun ... train_blip_h5.py --train_h5 t.h5 --val_h5 v.h5 "
            "--offline_models_dir ./offline_models\n"
        ),
    )

    # Download mode (mutually exclusive with training)
    ap.add_argument(
        "--download_models", action="store_true",
        help="Download all required models to --offline_models_dir and exit. "
             "Run this on a machine WITH internet before transferring to GPU cluster."
    )

    g = ap.add_argument_group("Offline Models")
    g.add_argument(
        "--offline_models_dir", type=str, default="./offline_models",
        help="Directory for pre-downloaded models. Used both for --download_models "
             "and for loading during training. (default: ./offline_models)"
    )

    g = ap.add_argument_group("Data")
    g.add_argument("--train_h5", type=str, default=None)
    g.add_argument("--val_h5", type=str, default=None)
    g.add_argument("--image_key", type=str, default=None)
    g.add_argument(
        "--caption_keys", type=str, nargs="*", default=None,
        help="HDF5 column names to concatenate as caption. "
             "Default: input_category input_subcategory input_gender "
             "input_department input_composition input_description"
    )
    g.add_argument("--h5_in_memory", action="store_true",
                   help="Load entire H5 file into RAM. Critical for multi-GPU speed.")

    g.add_argument("--max_train_items", type=int, default=None)
    g.add_argument("--max_val_items", type=int, default=None)

    g = ap.add_argument_group("Model")
    g.add_argument("--model_name", type=str, default=BLIP_DEFAULT_MODEL)
    g.add_argument("--resume_from", type=str, default=None)

    g = ap.add_argument_group("Training")
    g.add_argument("--epochs", type=int, default=3)
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_workers", type=int, default=8)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--warmup_ratio", type=float, default=0.03)
    g.add_argument("--grad_accum", type=int, default=1)
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--max_text_len", type=int, default=64)
    g.add_argument("--resize", type=int, default=None)

    g = ap.add_argument_group("Generation")
    g.add_argument("--gen_max_new_tokens", type=int, default=32)
    g.add_argument("--gen_num_beams", type=int, default=3)

    g = ap.add_argument_group("Misc")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--use_compile", action="store_true")
    g.add_argument("--no_amp", action="store_true")
    g.add_argument("--log_every", type=int, default=20)
    g.add_argument("--conditional_prompt", type=str, default=None)

    # ADD NEW ARGUMENT GROUP
    g = ap.add_argument_group("LoRA Configuration")
    g.add_argument(
        "--use_lora", action="store_true",
        help="Enable LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning"
    )
    g.add_argument(
        "--lora_r", type=int, default=8,
        help="LoRA attention dimension (rank). Higher = more capacity. (default: 8)"
    )
    g.add_argument(
        "--lora_alpha", type=int, default=16,
        help="LoRA alpha (scaling factor). Typically 2*r. (default: 16)"
    )
    g.add_argument(
        "--lora_dropout", type=float, default=0.1,
        help="LoRA dropout probability. (default: 0.1)"
    )
    g.add_argument(
        "--lora_target_modules", type=str, nargs="+", default=None,
        help="Target modules for LoRA. Default: q_proj v_proj (query and value projections)"
    )
    g.add_argument(
        "--lora_bias", type=str, default="none", choices=["none", "all", "lora_only"],
        help="Bias training strategy for LoRA. (default: none)"
    )

    return ap.parse_args()


def main():
    args = parse_args()
    setup_logging(verbose=True)

    # ---- Download mode: fetch all models and exit ----
    if args.download_models:
        logger.info("=" * 70)
        logger.info("MODE: Download Models for Offline Use")
        logger.info("=" * 70)
        download_all_models(args.offline_models_dir, args.model_name)
        logger.info("Done. Exiting.")
        return

    # ---- Training mode: requires train_h5 and val_h5 ----
    if not args.train_h5 or not args.val_h5:
        logger.error("--train_h5 and --val_h5 are required for training. "
                     "Use --download_models to download models first.")
        sys.exit(1)

    init_distributed()
    setup_logging(verbose=_is_main())

    logger.info("=" * 70)
    logger.info("BLIP Fine-Tuning — Starting")
    logger.info("=" * 70)

    config = build_config(args)
    logger.info(f"  Model          : {config.model_name}")
    logger.info(f"  Strategy       : {config.strategy}")
    logger.info(f"  Epochs         : {config.epochs}")
    logger.info(f"  Batch          : {config.batch_size} x {config.grad_accum} grad_accum")
    logger.info(f"  LR             : {config.lr}")
    logger.info(f"  Offline dir    : {config.offline_models_dir}")
    logger.info(f"  Output         : {config.run_dir}")

    engine = TrainingEngine(config)
    engine.run()

    logger.info("=" * 70)
    logger.info("BLIP Fine-Tuning — Complete")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
