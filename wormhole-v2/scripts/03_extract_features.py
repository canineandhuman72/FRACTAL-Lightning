#!/usr/bin/env python3
"""Stage 03: feature extraction for both SmolVLM models (Section 3).

For every image in manifests/images.csv (encode == 1):
  - the image is loaded from its PNG and its SHA-256 is checked against its name;
  - the installed Idefics3 processor (image splitting off, longest edge 512) builds pixel_values;
  - model.get_image_features() runs the vision encoder and connector exactly as the model's forward pass;
  - post-connector features  = out.pooler_output[0]        -> (64, D)   saved as float16 in features/<model>/<sha>.npz
  - pre-connector features   = out.last_hidden_state[0]    -> (1024, 768) saved as float16 in pre_connector/<model>/<sha>.npz
Each file is written atomically and skipped on re-run, so an interrupted run resumes where it stopped.
Forward passes: CPU, float32, torch threads = logical CPUs (Section 2).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEAT_DIR, IMG_DIR, MANIFEST_DIR, MODELS, MODEL_NAMES, N_TOKENS, PRE_DIR, PRE_TOKENS,  # noqa: E402
                    PRE_DIM, StageLog, read_csv, seed_everything, sha256_array, update_receipt,
                    update_receipt_key)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForImageTextToText  # noqa: E402

LOG = StageLog("03_extract_features")
PROC_KW = dict(do_image_splitting=False, size={"longest_edge": 512}, max_image_size={"longest_edge": 512})
KIND_ORDER = {"blank": 0, "moving_dot": 1}


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")          # np.savez appends .npz unless it is already there
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def main() -> None:
    t0 = time.time()
    seed_everything()
    torch.set_num_threads(os.cpu_count() or 4)

    rows = [r for r in read_csv(MANIFEST_DIR / "images.csv") if r["encode"] == "1"]
    # Check/anchor images first, then test-set images, then training images, so partial runs are still useful.
    def prio(r):
        return (KIND_ORDER.get(r["kind"], 2), 0 if "TEST" in r["units"] else 1, r["sha256"])
    rows.sort(key=prio)
    shas = [r["sha256"] for r in rows]
    assert len(shas) == len(set(shas)), "duplicate sha in images.csv"
    LOG(f"images to encode: {len(shas)} (threads={torch.get_num_threads()})")

    procs, models = {}, {}
    for name in MODEL_NAMES:
        m = MODELS[name]
        procs[name] = AutoImageProcessor.from_pretrained(m["repo"], revision=m["sha"], **PROC_KW)
        models[name] = AutoModelForImageTextToText.from_pretrained(m["repo"], revision=m["sha"],
                                                                   dtype=torch.float32).eval()
        LOG(f"loaded {name} ({type(models[name]).__name__}) @ {m['sha'][:12]}")

    def done(sha: str) -> bool:
        return all((FEAT_DIR / n / f"{sha}.npz").exists() and (PRE_DIR / n / f"{sha}.npz").exists()
                   for n in MODEL_NAMES)

    todo = [s for s in shas if not done(s)]
    LOG(f"already complete: {len(shas) - len(todo)}; to do: {len(todo)}")

    quant_rel = {n: [] for n in MODEL_NAMES}   # relative fp16 rounding error of the post-connector features
    t_start = time.time()
    for i, sha in enumerate(todo):
        img = Image.open(IMG_DIR / f"{sha}.png").convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        assert sha256_array(arr) == sha, f"image {sha} does not match its SHA-256 name"
        pv_ref = None
        for name in MODEL_NAMES:
            pv = procs[name](images=[img], return_tensors="pt")["pixel_values"]
            assert tuple(pv.shape) == (1, 1, 3, 512, 512), tuple(pv.shape)
            if pv_ref is None:
                pv_ref = pv
            else:
                assert torch.equal(pv, pv_ref), "the two processors disagree on pixel_values"
            if (FEAT_DIR / name / f"{sha}.npz").exists() and (PRE_DIR / name / f"{sha}.npz").exists():
                continue
            with torch.inference_mode():
                out = models[name].get_image_features(pixel_values=pv)
            post = out.pooler_output[0].float().numpy()          # (64, D)
            pre = out.last_hidden_state[0].float().numpy()       # (1024, 768)
            d = MODELS[name]["text_dim"]
            assert post.shape == (N_TOKENS, d), f"{name} post {post.shape} != {(N_TOKENS, d)}"
            assert pre.shape == (PRE_TOKENS, PRE_DIM), f"{name} pre {pre.shape} != {(PRE_TOKENS, PRE_DIM)}"
            post16, pre16 = post.astype(np.float16), pre.astype(np.float16)
            assert np.isfinite(post16).all() and np.isfinite(pre16).all(), "non-finite values after fp16 cast"
            nrm = float(np.linalg.norm(post))
            if nrm > 0:
                quant_rel[name].append(float(np.linalg.norm(post - post16.astype(np.float32)) / nrm))
            save_npz(FEAT_DIR / name / f"{sha}.npz", post=post16)
            save_npz(PRE_DIR / name / f"{sha}.npz", pre=pre16)
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            el = time.time() - t_start
            rate = (i + 1) / el
            eta = (len(todo) - i - 1) / rate if rate > 0 else float("nan")
            LOG(f"{i + 1}/{len(todo)} images  {rate:.2f} img/s  elapsed {el / 60:.1f} min  ETA {eta / 60:.1f} min")

    # ---- final integrity pass over the cache (cheap: shapes, dtype, finiteness)
    counts = {}
    for name in MODEL_NAMES:
        d = MODELS[name]["text_dim"]
        n_ok = 0
        for sha in shas:
            with np.load(FEAT_DIR / name / f"{sha}.npz") as z:
                p = z["post"]
                assert p.shape == (N_TOKENS, d) and p.dtype == np.float16, (name, sha, p.shape, p.dtype)
            with np.load(PRE_DIR / name / f"{sha}.npz") as z:
                q = z["pre"]
                assert q.shape == (PRE_TOKENS, PRE_DIM) and q.dtype == np.float16, (name, sha, q.shape, q.dtype)
            n_ok += 1
        counts[name] = {
            "post_shape": [N_TOKENS, d], "post_dtype": "float16",
            "pre_shape": [PRE_TOKENS, PRE_DIM], "pre_dtype": "float16",
            "n_files_verified": n_ok,
            "median_relative_fp16_rounding_error": float(np.median(quant_rel[name])) if quant_rel[name] else None,
            "max_relative_fp16_rounding_error": float(np.max(quant_rel[name])) if quant_rel[name] else None,
            "images_encoded_this_run": len(quant_rel[name]),
        }
        LOG(f"{name}: verified {n_ok} post/pre file pairs; shapes {counts[name]['post_shape']} / "
            f"{counts[name]['pre_shape']}")
    update_receipt("feature_extraction", {
        "images_total": len(shas), "per_model": counts,
        "processor_args": {"do_image_splitting": False, "size": {"longest_edge": 512},
                           "max_image_size": {"longest_edge": 512}},
        "forward": "model.get_image_features(pixel_values) on CPU, float32, batch of 1",
        "stored_as": "float16 .npz per image, keys: post (features), pre (vision-encoder output before connector)",
    })
    update_receipt_key("timing_s", "03_extract_features", round(time.time() - t0, 1))
    LOG("stage 03 done")


if __name__ == "__main__":
    main()
