"""Shared constants and helpers for the wormhole-v2 pipeline.

Every stage script imports this module. Nothing here touches the network or loads a model.
All randomness is derived from SEED (20261201) through rng_for(); Python's hash() is never used
because it is salted per process.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np

SEED = 20261201

ROOT = Path(__file__).resolve().parent.parent        # .../wormhole-v2
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = ROOT / "data"                              # git-ignored: COCO zip, PNG stimuli, feature caches, logs
IMG_DIR = DATA_DIR / "images"                         # <sha256>.png  (lossless 512x512 RGB)
FEAT_DIR = DATA_DIR / "features"                      # features/<model>/<sha256>.npz  key "post": (64, D) float16
PRE_DIR = DATA_DIR / "pre_connector"                  # pre_connector/<model>/<sha256>.npz  key "pre": (1024, 768) float16
LOG_DIR = DATA_DIR / "logs"
MANIFEST_DIR = ROOT / "manifests"
CHECKS_DIR = ROOT / "checks"
RESULTS_DIR = ROOT / "results"
RECEIPT_PATH = ROOT / "receipt.json"

MODELS = {
    "256M": {"repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
             "sha": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3", "text_dim": 576},
    "500M": {"repo": "HuggingFaceTB/SmolVLM-500M-Instruct",
             "sha": "753c1752602b5e739af7a7fa6947a635051897a3", "text_dim": 960},
}
MODEL_NAMES = ("256M", "500M")
DIRECTIONS = {"256M_to_500M": ("256M", "500M"), "500M_to_256M": ("500M", "256M")}

N_TOKENS = 64          # 8 x 8 grid after the connector's pixel shuffle (scale_factor 4)
GRID = 8
CELL = 64              # pixels per grid cell on the 512 canvas
CANVAS = 512
PRE_TOKENS = 1024      # 32 x 32 patches of 16 px before the connector
PRE_DIM = 768          # SigLIP-B hidden size

# Tint geometry: half-open (x0, x1, y0, y1) on the 512 canvas.
# These are the earlier run's 256-px boxes [22,66,120,187] and [136,66,234,187] scaled by 2.
BOXES = {"left": (44, 240, 132, 374), "right": (272, 468, 132, 374)}
PALETTES = {
    "red_blue": ((204, 48, 56), (22, 74, 198)),          # #cc3038 , #164ac6
    "yellow_purple": ((234, 190, 20), (139, 50, 169)),   # #eabe14 , #8b32a9
    "gray": ((128, 128, 128), (128, 128, 128)),          # #808080 on both boxes (baseline only)
}
PATTERNS = ("uniform_0.5", "uniform_1.0", "ramp_0.5")
STRENGTH = {"uniform_0.5": 0.5, "uniform_1.0": 1.0}     # test patterns and their strength
TINT_PALETTES = ("red_blue", "yellow_purple")
VARIANTS = tuple((p, c, a) for p in PATTERNS for c in TINT_PALETTES for a in (0, 1))
TEST_VARIANTS = tuple(v for v in VARIANTS if v[0] in STRENGTH)
assert len(VARIANTS) == 12 and len(TEST_VARIANTS) == 8

DOMAINS = ("photo", "interface", "line")
N_BOOT = 2000
RIDGE_C = (0.02, 0.2, 2.0, 20.0, 100.0)
PCR_K = (16, 64, 256)
N_FOLDS = 5


def variant_key(v: tuple) -> str:
    return f"{v[0]}|{v[1]}|a{v[2]}"


def rng_for(*tags) -> np.random.Generator:
    """Deterministic generator from SEED and string/int tags (crc32 of strings, stable across runs)."""
    entropy = [SEED] + [int(t) if isinstance(t, (int, np.integer)) else zlib.crc32(str(t).encode("utf-8"))
                        for t in tags]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
    except ImportError:
        pass


def sha256_array(arr: np.ndarray) -> str:
    """SHA-256 of the raw C-ordered buffer. For images: uint8 (512, 512, 3)."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def update_receipt(section: str, payload: dict) -> None:
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8")) if RECEIPT_PATH.exists() else {}
    rec[section] = payload
    rec["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = RECEIPT_PATH.with_name("receipt.json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, RECEIPT_PATH)


def update_receipt_key(section: str, key: str, value) -> None:
    """Set receipt[section][key] without disturbing other keys in the section (used for per-stage timings)."""
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8")) if RECEIPT_PATH.exists() else {}
    rec.setdefault(section, {})[key] = value
    rec["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = RECEIPT_PATH.with_name("receipt.json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, RECEIPT_PATH)


class StageLog:
    """Prints to stdout and appends to data/logs/<stage>.log (git-ignored)."""

    def __init__(self, stage: str):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"{stage}.log"
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- tinting (Section 4)

def fill_boxes(base: np.ndarray, pattern: str, palette: str, assignment: int) -> np.ndarray:
    """Blend the two boxes: pixel = (1 - a) * pixel + a * color, a = strength at that pixel.

    assignment 0: left box gets the palette's first colour, right box the second. assignment 1: swapped.
    Strength per row: uniform_0.5 -> 0.5, uniform_1.0 -> 1.0, ramp_0.5 -> linspace(0, 0.5) from box top to bottom.
    Result is rounded to the nearest integer (np.rint) and stored as uint8. Pixels outside the boxes are unchanged.
    """
    assert base.shape == (CANVAS, CANVAS, 3) and base.dtype == np.uint8
    c_first, c_second = PALETTES[palette]
    colors = ({"left": c_first, "right": c_second} if assignment == 0
              else {"left": c_second, "right": c_first})
    out = base.astype(np.float64)
    for side, (x0, x1, y0, y1) in BOXES.items():
        h = y1 - y0
        if pattern == "uniform_0.5":
            a = np.full(h, 0.5)
        elif pattern == "uniform_1.0":
            a = np.full(h, 1.0)
        elif pattern == "ramp_0.5":
            a = np.linspace(0.0, 0.5, h)
        else:
            raise ValueError(f"unknown pattern {pattern}")
        a3 = a[:, None, None]
        col = np.asarray(colors[side], dtype=np.float64)[None, None, :]
        region = out[y0:y1, x0:x1, :]
        out[y0:y1, x0:x1, :] = (1.0 - a3) * region + a3 * col
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gray_image(base: np.ndarray) -> np.ndarray:
    """Both boxes filled with #808080 at uniform strength 1.0."""
    return fill_boxes(base, "uniform_1.0", "gray", 0)


def box_mask() -> np.ndarray:
    m = np.zeros((CANVAS, CANVAS), dtype=bool)
    for x0, x1, y0, y1 in BOXES.values():
        m[y0:y1, x0:x1] = True
    return m
