#!/usr/bin/env python3
"""Stage 00: environment record, model commit resolution, pinned downloads, installed-source check,
and the Section 7 encoder comparison (SHA-256 of every vision-encoder tensor, by parameter name).

Outputs: receipt.json [environment, models, processor, encoder_check], checks/encoder_hash.csv,
checks/installed_source_check.txt.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CHECKS_DIR, MODELS, MODEL_NAMES, SEED, StageLog, seed_everything,  # noqa: E402
                    update_receipt, update_receipt_key, write_csv, sha256_file)

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import safetensors  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import huggingface_hub  # noqa: E402
from huggingface_hub import model_info, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoImageProcessor  # noqa: E402

LOG = StageLog("00_env_and_models")
VISION_PREFIX = "model.vision_model."
PROC_KW = dict(do_image_splitting=False, size={"longest_edge": 512}, max_image_size={"longest_edge": 512})


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def mem_gib() -> float:
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        pass
    return float("nan")


def tensor_sha256(t: torch.Tensor) -> str:
    """Hash of the stored bytes. bfloat16 is viewed as int16 (same element size) so no value is re-rounded."""
    t = t.contiguous()
    raw = t.view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def source_check_text() -> str:
    import transformers.models.idefics3.modeling_idefics3 as M
    parts = [
        f"transformers {transformers.__version__}  module {M.__file__}",
        "",
        "### Idefics3ForConditionalGeneration.get_image_features (returns vision output + connector output)",
        inspect.getsource(M.Idefics3ForConditionalGeneration.get_image_features),
        "### Idefics3Model.get_image_features (pooler_output = connector output, split per sample)",
        inspect.getsource(M.Idefics3Model.get_image_features),
        "### Idefics3Connector (pixel_shuffle then modality projection)",
        inspect.getsource(M.Idefics3Connector),
    ]
    try:
        from transformers.models.idefics3 import image_processing_pil_idefics3 as P
        cls = P.Idefics3ImageProcessorPil
        for name in ("_preprocess", "preprocess"):
            if name in cls.__dict__:
                parts += [f"### {cls.__name__}.{name} (square step when do_image_splitting is False)",
                          inspect.getsource(cls.__dict__[name])]
                break
    except Exception as e:  # recorded, not fatal: the processor's behaviour is also asserted in stage 03
        parts.append(f"(could not read processor source: {type(e).__name__}: {e})")
    return "\n".join(parts) + "\n"


def main() -> None:
    t0 = time.time()
    seed_everything()
    torch.set_num_threads(os.cpu_count() or 4)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_gib": mem_gib(),
        "gpu": "none (no CUDA device; CPU float32 per Section 2)",
        "device": "cpu",
        "forward_dtype": "float32",
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "seed": SEED,
    }
    LOG(f"environment: {env}")
    update_receipt("environment", env)

    # ---- resolve current commit SHAs and assert they match the pinned values used everywhere else
    models_rec = {}
    for name in MODEL_NAMES:
        m = MODELS[name]
        info = model_info(m["repo"])
        assert info.sha == m["sha"], f"{m['repo']}: hub sha {info.sha} != pinned {m['sha']}"
        local = Path(snapshot_download(
            m["repo"], revision=m["sha"],
            allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json", "processor_config.json"]))
        weights = local / "model.safetensors"
        models_rec[name] = {
            "repo": m["repo"], "revision_sha": info.sha, "resolved_by": "huggingface_hub.model_info(...).sha",
            "model_safetensors_bytes": weights.stat().st_size,
            "model_safetensors_sha256": sha256_file(weights),
            "text_dim": m["text_dim"],
        }
        LOG(f"{name}: {m['repo']} @ {info.sha}  weights {weights.stat().st_size / 1e6:.1f} MB")
    update_receipt("models", models_rec)

    # ---- installed-source check (Section 3: read the installed library, do not rely on memory)
    src = source_check_text()
    (CHECKS_DIR / "installed_source_check.txt").write_text(src, encoding="utf-8")
    LOG("wrote checks/installed_source_check.txt")

    # ---- processor: image splitting off, longest edge 512 (see stage 03 for the per-image assertion)
    proc_rec = {}
    for name in MODEL_NAMES:
        m = MODELS[name]
        proc = AutoImageProcessor.from_pretrained(m["repo"], revision=m["sha"], **PROC_KW)
        proc_rec[name] = {"class": type(proc).__name__, "do_image_splitting": False,
                          "size": PROC_KW["size"], "max_image_size": PROC_KW["max_image_size"]}
        LOG(f"{name} processor: {type(proc).__name__}")
    update_receipt("processor", proc_rec)

    # ---- Section 7 encoder comparison: SHA-256 of every tensor in each vision encoder, by name
    tensors = {}
    values = {}          # float32 copies, used only for the relative-difference summary below
    prefixes = {}
    for name in MODEL_NAMES:
        path = Path(snapshot_download(MODELS[name]["repo"], revision=MODELS[name]["sha"],
                                      allow_patterns=["model.safetensors"])) / "model.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            top = sorted({".".join(k.split(".")[:2]) for k in keys})
            prefixes[name] = top
            vis = [k for k in keys if k.startswith(VISION_PREFIX)]
            info = {}
            values[name] = {}
            for k in vis:
                t = f.get_tensor(k)
                info[k] = {"shape": tuple(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                           "sha256": tensor_sha256(t)}
                values[name][k] = t.float().clone()
            tensors[name] = info
        LOG(f"{name}: {len(keys)} tensors total, {len(vis)} under '{VISION_PREFIX}'; top prefixes {top}")
    assert all(len(tensors[n]) > 0 for n in MODEL_NAMES), "no vision-encoder tensors found; check VISION_PREFIX"

    names = sorted(set(tensors["256M"]) | set(tensors["500M"]))
    rows = []
    for k in names:
        a, b = tensors["256M"].get(k), tensors["500M"].get(k)
        rel = ""
        if a is not None and b is not None and a["shape"] == b["shape"]:
            va, vb = values["256M"][k], values["500M"][k]
            rel = float((va - vb).norm() / va.norm()) if float(va.norm()) > 0 else float("nan")
        rows.append({
            "parameter": k,
            "in_256M": a is not None, "in_500M": b is not None,
            "shape_256M": "" if a is None else str(a["shape"]), "shape_500M": "" if b is None else str(b["shape"]),
            "dtype_256M": "" if a is None else a["dtype"], "dtype_500M": "" if b is None else b["dtype"],
            "sha256_256M": "" if a is None else a["sha256"], "sha256_500M": "" if b is None else b["sha256"],
            "shape_match": a is not None and b is not None and a["shape"] == b["shape"],
            "hash_match": a is not None and b is not None and a["sha256"] == b["sha256"],
            "relative_l2_diff_256M_vs_500M": rel,
        })
    write_csv(CHECKS_DIR / "encoder_hash.csv", rows)

    both = [r for r in rows if r["in_256M"] and r["in_500M"]]
    rels = np.array([r["relative_l2_diff_256M_vs_500M"] for r in both], dtype=np.float64)
    enc = {
        "vision_prefix": VISION_PREFIX,
        "top_level_prefixes": prefixes,
        "n_vision_tensors_256M": len(tensors["256M"]),
        "n_vision_tensors_500M": len(tensors["500M"]),
        "n_names_in_both": len(both),
        "n_names_matching_shape": sum(r["shape_match"] for r in both),
        "n_names_identical_hash": sum(r["hash_match"] for r in both),
        "all_tensors_identical": (len(both) == len(tensors["256M"]) == len(tensors["500M"])
                                  and all(r["hash_match"] for r in both)),
        "hash_method": "SHA-256 of stored tensor bytes (bfloat16 viewed as int16)",
        "relative_l2_diff_256M_vs_500M": {
            "median": float(np.median(rels)), "min": float(np.min(rels)), "max": float(np.max(rels)),
            "definition": "||W_256M - W_500M||_2 / ||W_256M||_2 per tensor (float32 values)"},
    }
    LOG(f"encoder check: {enc['n_names_in_both']} names in both, {enc['n_names_matching_shape']} shape-match, "
        f"{enc['n_names_identical_hash']} identical hashes, all identical = {enc['all_tensors_identical']}")
    update_receipt("encoder_check", enc)
    update_receipt_key("timing_s", "00_env_and_models", round(time.time() - t0, 1))
    LOG("stage 00 done")


if __name__ == "__main__":
    main()
