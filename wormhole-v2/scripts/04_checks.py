#!/usr/bin/env python3
"""Stage 04: checks before fitting (Section 7).

1. Moving dot: 64 images (black filled circle, radius 24, centred in each cell of the 8 x 8 grid) against a
   blank white image. For each model, the token with the largest residual L2 norm is compared with the cell
   index (row-major). Also the fraction of images where the two models pick the same token.
   Pass = agreement >= 90%. Below 90% the run continues, and summary.md gets a warning (Section 7).
2. Cross-model pre-connector comparison on the 64 dot images (informational, because the encoder weights differ).
3. Determinism: 5 test-set images are encoded twice per model in fresh forward passes; the largest absolute
   difference is reported, along with the difference from the stored float16 features.

Outputs: checks/moving_dot.csv, checks/determinism.txt, checks/pre_connector_cross_model.txt, receipt.json [checks].
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CHECKS_DIR, FEAT_DIR, IMG_DIR, MANIFEST_DIR, MODELS, MODEL_NAMES, N_TOKENS, PRE_DIR,  # noqa: E402
                    PRE_TOKENS, PRE_DIM, StageLog, read_csv, seed_everything, sha256_array, update_receipt,
                    update_receipt_key, write_csv)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForImageTextToText  # noqa: E402

LOG = StageLog("04_checks")
PROC_KW = dict(do_image_splitting=False, size={"longest_edge": 512}, max_image_size={"longest_edge": 512})
AGREE_THRESHOLD = 0.90


def load_post(name: str, sha: str) -> np.ndarray:
    with np.load(FEAT_DIR / name / f"{sha}.npz") as z:
        return z["post"].astype(np.float64)


def load_pre(name: str, sha: str) -> np.ndarray:
    with np.load(PRE_DIR / name / f"{sha}.npz") as z:
        return z["pre"].astype(np.float64)


def moving_dot_check(images: list[dict]) -> dict:
    dots = sorted((r for r in images if r["kind"] == "moving_dot"), key=lambda r: int(r["cell"]))
    blank = [r for r in images if r["kind"] == "blank"]
    assert len(dots) == 64 and len(blank) == 1, (len(dots), len(blank))
    blank_sha = blank[0]["sha256"]
    rows = []
    preds = {n: [] for n in MODEL_NAMES}
    tops = {n: [] for n in MODEL_NAMES}
    for r in dots:
        cell = int(r["cell"])
        row, col = divmod(cell, 8)
        rec = {"cell": cell, "row": row, "col": col}
        for n in MODEL_NAMES:
            resid = load_post(n, r["sha256"]) - load_post(n, blank_sha)          # (64, D)
            norms = np.linalg.norm(resid, axis=1)
            assert norms.shape == (N_TOKENS,)
            pred = int(np.argmax(norms))
            srt = np.sort(norms)
            preds[n].append(pred)
            tops[n].append(float(norms[pred]))
            rec[f"pred_{n}"] = pred
            rec[f"correct_{n}"] = pred == cell
            rec[f"top_norm_{n}"] = round(float(norms[pred]), 6)
            rec[f"top_to_second_ratio_{n}"] = round(float(srt[-1] / srt[-2]), 4) if srt[-2] > 0 else ""
        rec["same_token"] = rec["pred_256M"] == rec["pred_500M"]
        rows.append(rec)
    write_csv(CHECKS_DIR / "moving_dot.csv", rows)
    acc = {n: float(np.mean([p == c for p, c in zip(preds[n], range(64))])) for n in MODEL_NAMES}
    agree = float(np.mean([a == b for a, b in zip(preds["256M"], preds["500M"])]))
    return {
        "n_images": 64, "accuracy_256M_argmax_equals_cell": acc["256M"],
        "accuracy_500M_argmax_equals_cell": acc["500M"], "agreement_same_token_256M_500M": agree,
        "agreement_threshold": AGREE_THRESHOLD, "pass": bool(agree >= AGREE_THRESHOLD),
        "criterion": "agreement >= 90% of positions (Section 7)",
        "token_order": "row-major, token index = row * 8 + col (verified by accuracy above)",
    }


def moving_dot_diagnostics(images: list[dict]) -> str:
    """Diagnostics only (no protocol effect): where the peak token lands relative to the dot, and how much of
    the residual norm sits in the 3 x 3 neighbourhood of the true cell (uniform spread would give 9/64 = 0.141)."""
    dots = sorted((r for r in images if r["kind"] == "moving_dot"), key=lambda r: int(r["cell"]))
    blank_sha = [r for r in images if r["kind"] == "blank"][0]["sha256"]
    out = ["Moving-dot diagnostics (informational; the pass/fail rule uses only the argmax agreement).",
           "Chebyshev distance in grid cells between the peak token and the true cell, and the share of total",
           "residual norm inside the 3 x 3 neighbourhood of the true cell (uniform spread = 9/64 = 0.1406).", ""]
    for n in MODEL_NAMES:
        dist, mass, transposed = [], [], 0
        for r in dots:
            rr, cc = divmod(int(r["cell"]), 8)
            norms = np.linalg.norm(load_post(n, r["sha256"]) - load_post(n, blank_sha), axis=1)
            peak = int(np.argmax(norms))
            pr, pc = divmod(peak, 8)
            dist.append(max(abs(pr - rr), abs(pc - cc)))
            transposed += int(peak == cc * 8 + rr)
            nb = [t for t in range(64) if abs(t // 8 - rr) <= 1 and abs(t % 8 - cc) <= 1]
            mass.append(float(norms[nb].sum() / norms.sum()))
        hist = {d: dist.count(d) for d in sorted(set(dist))}
        out += [f"{n}: peak distance histogram (cells -> count) {hist}",
                f"{n}: mean peak distance {np.mean(dist):.3f} cells; median share of norm in 3x3 {np.median(mass):.4f}",
                f"{n}: peaks at the transposed position (col*8+row): {transposed} of 64", ""]
    return "\n".join(out) + "\n"


def cross_model_pre(images: list[dict]) -> dict:
    dots = [r for r in images if r["kind"] == "moving_dot"]
    cos = []
    for r in dots:
        a = load_pre("256M", r["sha256"]).reshape(-1)
        b = load_pre("500M", r["sha256"]).reshape(-1)
        cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    return {"n_images": len(cos), "mean_cosine_256M_vs_500M_pre_connector": float(np.mean(cos)),
            "min": float(np.min(cos)), "max": float(np.max(cos)),
            "shape": [PRE_TOKENS, PRE_DIM], "note": "flattened (1024 x 768) pre-connector outputs"}


def determinism_check(records: list[dict]) -> dict:
    seen, picks = set(), []
    for r in records:
        if r["unit"] == "TEST" and r["scene_id"] not in seen:
            seen.add(r["scene_id"])
            picks.append(r["tinted_sha256"])
        if len(picks) == 5:
            break
    assert len(picks) == 5
    torch.set_num_threads(os.cpu_count() or 4)
    out = {}
    for name in MODEL_NAMES:
        m = MODELS[name]
        proc = AutoImageProcessor.from_pretrained(m["repo"], revision=m["sha"], **PROC_KW)
        model = AutoModelForImageTextToText.from_pretrained(m["repo"], revision=m["sha"], dtype=torch.float32).eval()
        d_run, d_post_stored, d_pre_stored = 0.0, 0.0, 0.0
        for sha in picks:
            img = Image.open(IMG_DIR / f"{sha}.png").convert("RGB")
            assert sha256_array(np.asarray(img, dtype=np.uint8)) == sha
            pv = proc(images=[img], return_tensors="pt")["pixel_values"]
            runs = []
            for _ in range(2):
                with torch.inference_mode():
                    o = model.get_image_features(pixel_values=pv)
                runs.append((o.pooler_output[0].float().numpy(), o.last_hidden_state[0].float().numpy()))
            d_run = max(d_run, float(np.max(np.abs(runs[0][0] - runs[1][0]))),
                        float(np.max(np.abs(runs[0][1] - runs[1][1]))))
            stored_post = load_post(name, sha)
            stored_pre = load_pre(name, sha)
            d_post_stored = max(d_post_stored, float(np.max(np.abs(runs[0][0].astype(np.float16).astype(np.float64) - stored_post))))
            d_pre_stored = max(d_pre_stored, float(np.max(np.abs(runs[0][1].astype(np.float16).astype(np.float64) - stored_pre))))
        out[name] = {"max_abs_diff_run1_vs_run2_fp32": d_run,
                     "max_abs_diff_fresh_fp16_vs_stored_post": d_post_stored,
                     "max_abs_diff_fresh_fp16_vs_stored_pre": d_pre_stored}
        LOG(f"determinism {name}: run-to-run max |diff| = {d_run:.3e}; fresh vs stored post {d_post_stored:.3e}, "
            f"pre {d_pre_stored:.3e}")
        del model
    out["images"] = picks
    return out


def main() -> None:
    t0 = time.time()
    seed_everything()
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    images = read_csv(MANIFEST_DIR / "images.csv")
    records = read_csv(MANIFEST_DIR / "records.csv")

    md = moving_dot_check(images)
    LOG(f"moving dot: acc 256M {md['accuracy_256M_argmax_equals_cell']:.3f}, 500M {md['accuracy_500M_argmax_equals_cell']:.3f}, "
        f"agreement {md['agreement_same_token_256M_500M']:.3f} -> {'PASS' if md['pass'] else 'FAIL (warning)'}")
    update_receipt_key("checks", "moving_dot", md)
    (CHECKS_DIR / "moving_dot_diagnostics.txt").write_text(moving_dot_diagnostics(images), encoding="utf-8")

    xm = cross_model_pre(images)
    (CHECKS_DIR / "pre_connector_cross_model.txt").write_text(
        "Pre-connector (vision encoder output) comparison between the two models on the 64 moving-dot images.\n"
        f"Mean cosine (flattened 1024x768): {xm['mean_cosine_256M_vs_500M_pre_connector']:.6f} "
        f"(min {xm['min']:.6f}, max {xm['max']:.6f}).\n"
        "The encoder weights differ in every tensor (checks/encoder_hash.csv), so this is expected to be well below 1.\n",
        encoding="utf-8")
    update_receipt_key("checks", "pre_connector_cross_model", xm)
    LOG(f"pre-connector cross-model mean cosine {xm['mean_cosine_256M_vs_500M_pre_connector']:.4f}")

    det = determinism_check(records)
    lines = ["Determinism: 5 test-set images, each encoded twice per model in fresh forward passes (CPU, float32, batch 1).",
             f"Images (SHA-256): {', '.join(det['images'])}", ""]
    for n in MODEL_NAMES:
        d = det[n]
        lines += [f"{n}:",
                  f"  largest absolute difference, run 1 vs run 2 (fp32, post and pre): {d['max_abs_diff_run1_vs_run2_fp32']:.6e}",
                  f"  largest absolute difference, fresh fp16-rounded vs stored post features: {d['max_abs_diff_fresh_fp16_vs_stored_post']:.6e}",
                  f"  largest absolute difference, fresh fp16-rounded vs stored pre features: {d['max_abs_diff_fresh_fp16_vs_stored_pre']:.6e}"]
    (CHECKS_DIR / "determinism.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    update_receipt_key("checks", "determinism", det)
    update_receipt_key("timing_s", "04_checks", round(time.time() - t0, 1))
    LOG("stage 04 done")


if __name__ == "__main__":
    main()
