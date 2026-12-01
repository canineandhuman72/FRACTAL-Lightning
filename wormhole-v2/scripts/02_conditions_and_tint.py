#!/usr/bin/env python3
"""Stage 02: calibration conditions (Section 5), the shared test set (Section 4), tinting (Section 4),
and the moving-dot / blank images used by the Section 7 check.

Outputs: manifests/conditions.csv (one row per unit, with balance counts),
manifests/records.csv (one row per record), manifests/images.csv (one row per image to encode),
data/images/<sha256>.png (gray, tinted, moving-dot, blank).

Design notes (interpretations are also listed in DEVIATIONS.md):
- A: seeds 1..5 use disjoint pairs of photo scenes (10 distinct scenes); all 12 variants per scene.
- B and C: scenes are drawn per (condition, seed) from the training pool with domain counts allocated
  in proportion to the pool (largest-remainder rounding, ties to photo, then interface, then line).
- B: a seeded permutation P of the 12 variants is repeated twice (24 slots); scene i takes slots
  [i*v, (i+1)*v) with v = 24/S, so every variant appears exactly twice in each condition-seed.
- C: scene i takes variant P[i mod 12] for a seeded permutation P, so variants rotate evenly.
"""
from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BOXES, DOMAINS, IMG_DIR, MANIFEST_DIR, PATTERNS, TINT_PALETTES, VARIANTS,  # noqa: E402
                    TEST_VARIANTS, StageLog, fill_boxes, gray_image, read_csv, rng_for, sha256_array,
                    seed_everything, update_receipt, update_receipt_key, variant_key, write_csv)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

LOG = StageLog("02_conditions_and_tint")
N_TRAIN_VARIANTS_PER_A = 12


def allocate(n: int, pool: dict[str, int]) -> dict[str, int]:
    """Largest-remainder proportional allocation of n scenes across domains. Ties: photo, interface, line."""
    total = sum(pool.values())
    quota = {d: n * pool[d] / total for d in DOMAINS}
    base = {d: int(np.floor(quota[d])) for d in DOMAINS}
    rem = n - sum(base.values())
    order = sorted(DOMAINS, key=lambda d: (-(quota[d] - base[d]), DOMAINS.index(d)))
    for d in order[:rem]:
        base[d] += 1
    assert sum(base.values()) == n
    return base


def draw_scenes(counts: dict[str, int], pool_by_dom: dict[str, list[str]], tags: tuple) -> list[str]:
    rng = rng_for(*tags)
    chosen = []
    for d in DOMAINS:
        k = counts[d]
        if k:
            idx = rng.choice(len(pool_by_dom[d]), size=k, replace=False)
            chosen += [pool_by_dom[d][i] for i in idx]
    order = rng.permutation(len(chosen))
    return [chosen[i] for i in order]


def moving_dot(row: int, col: int) -> np.ndarray:
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    cx, cy = col * 64 + 32, row * 64 + 32
    ImageDraw.Draw(img).ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=(0, 0, 0))
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    t0 = time.time()
    seed_everything()
    scenes = read_csv(MANIFEST_DIR / "scenes.csv")
    by_id = {s["scene_id"]: s for s in scenes}
    pool_by_dom = {d: sorted(s["scene_id"] for s in scenes if s["domain"] == d and s["split"] == "pool")
                   for d in DOMAINS}
    test_by_dom = {d: sorted(s["scene_id"] for s in scenes if s["domain"] == d and s["split"] == "test")
                   for d in DOMAINS}
    pool_counts = {d: len(v) for d, v in pool_by_dom.items()}
    assert pool_counts == {"photo": 1090, "interface": 130, "line": 130}, pool_counts
    test_scene_ids = sorted(sid for d in DOMAINS for sid in test_by_dom[d])
    assert len(test_scene_ids) == 200

    # ------------------------------------------------------------------ design
    units = []   # dicts: unit, condition, seed, param, role, scenes(list), records(list of (scene, variant))

    photo_pool = pool_by_dom["photo"]
    perm = rng_for("A").permutation(len(photo_pool))
    for k in range(5):
        seed = k + 1
        s1, s2 = photo_pool[perm[2 * k]], photo_pool[perm[2 * k + 1]]
        recs = [(s, v) for s in (s1, s2) for v in VARIANTS]
        units.append(dict(unit=f"A_s{seed}", condition="A", seed=seed, param="", role="train",
                          scenes=[s1, s2], records=recs))

    for S in (6, 12, 24):
        counts = allocate(S, pool_counts)
        v_per = 24 // S
        assert v_per * S == 24
        for seed in range(1, 6):
            scenes_u = draw_scenes(counts, pool_by_dom, ("B", S, seed))
            P = rng_for("Bvar", S, seed).permutation(len(VARIANTS))
            R = [int(x) for x in P] + [int(x) for x in P]
            recs = []
            for i, s in enumerate(scenes_u):
                for j in range(v_per):
                    recs.append((s, VARIANTS[R[i * v_per + j]]))
            units.append(dict(unit=f"B_S{S}_s{seed}", condition=f"B_S{S}", seed=seed, param=S, role="train",
                              scenes=scenes_u, records=recs, domain_counts=counts))

    for N, n_seeds in ((100, 3), (300, 3), (1000, 1)):
        counts = allocate(N, pool_counts)
        for seed in range(1, n_seeds + 1):
            scenes_u = draw_scenes(counts, pool_by_dom, ("C", N, seed))
            P = rng_for("Cvar", N, seed).permutation(len(VARIANTS))
            recs = [(s, VARIANTS[int(P[i % len(VARIANTS)])]) for i, s in enumerate(scenes_u)]
            units.append(dict(unit=f"C_N{N}_s{seed}", condition=f"C_N{N}", seed=seed, param=N, role="train",
                              scenes=scenes_u, records=recs, domain_counts=counts))

    test_recs = [(s, v) for s in test_scene_ids for v in TEST_VARIANTS]
    units.append(dict(unit="TEST", condition="TEST", seed="", param="", role="test",
                      scenes=test_scene_ids, records=test_recs))

    # ------------------------------------------------------------------ structural assertions
    train_scene_union = set()
    for u in units:
        if u["role"] != "train":
            continue
        train_scene_union |= set(u["scenes"])
        assert len(set(u["scenes"])) == len(u["scenes"]), f"{u['unit']}: repeated scene"
        assert all(by_id[s]["split"] == "pool" for s in u["scenes"]), f"{u['unit']}: non-pool scene"
        per_scene = defaultdict(list)
        for s, v in u["records"]:
            per_scene[s].append(v)
        assert all(len(set(vs)) == len(vs) for vs in per_scene.values()), f"{u['unit']}: repeated variant in scene"
    assert not (train_scene_union & set(test_scene_ids)), "scene leakage between train pool and test"
    for u in units:
        if u["unit"].startswith("A_"):
            assert all(by_id[s]["domain"] == "photo" for s in u["scenes"]), "A must use photos only"
            assert len(u["records"]) == 24 and len(u["scenes"]) == 2
        if u["unit"].startswith("B_"):
            assert len(u["records"]) == 24, u["unit"]
        if u["unit"].startswith("C_"):
            assert len(u["records"]) == u["param"], u["unit"]
    a_scenes = [s for u in units if u["unit"].startswith("A_") for s in u["scenes"]]
    assert len(set(a_scenes)) == 10, "A seeds must use 10 distinct photo scenes"
    assert len(units) == 5 + 15 + 7 + 1, len(units)  # A: 5 seeds; B: 3 sizes x 5 seeds; C: 3 x 3 seeds + 1 x 1 seed; TEST

    # ------------------------------------------------------------------ images
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    base_cache = {}

    def base_of(scene_id: str) -> np.ndarray:
        if scene_id not in base_cache:
            sha = by_id[scene_id]["base_sha256"]
            arr = np.asarray(Image.open(IMG_DIR / f"{sha}.png").convert("RGB"), dtype=np.uint8)
            assert sha256_array(arr) == sha, f"base image hash mismatch for {scene_id}"
            base_cache[scene_id] = arr
        return base_cache[scene_id]

    images = {}   # sha -> dict(row)
    units_using = defaultdict(set)

    def store(arr: np.ndarray, meta: dict, unit: str) -> str:
        sha = sha256_array(arr)
        p = IMG_DIR / f"{sha}.png"
        if not p.exists():
            Image.fromarray(arr, "RGB").save(p, format="PNG", compress_level=6)
        back = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        assert sha256_array(back) == sha, "PNG round-trip changed pixels"
        if sha not in images:
            images[sha] = dict(sha256=sha, encode="1", **meta)
        units_using[sha].add(unit)
        return sha

    all_scenes_needed = sorted(set(s for u in units for s in u["scenes"]))
    gray_sha = {}
    for sid in all_scenes_needed:
        gray_sha[sid] = store(gray_image(base_of(sid)),
                              dict(kind="gray", scene_id=sid, domain=by_id[sid]["domain"],
                                   split=by_id[sid]["split"], pattern="", palette="gray", assignment=""),
                              "")   # units are attached below, from the records that use this scene
    LOG(f"gray images: {len(gray_sha)} scenes")

    rec_rows = []
    tinted_cache = {}
    for u in units:
        for rank, (sid, v) in enumerate(u["records"]):
            pattern, palette, assignment = v
            key = (sid, v)
            if key not in tinted_cache:
                arr = fill_boxes(base_of(sid), pattern, palette, assignment)
                tinted_cache[key] = store(arr, dict(kind="tinted", scene_id=sid, domain=by_id[sid]["domain"],
                                                    split=by_id[sid]["split"], pattern=pattern,
                                                    palette=palette, assignment=assignment), u["unit"])
            else:
                units_using[tinted_cache[key]].add(u["unit"])
            units_using[gray_sha[sid]].add(u["unit"])
            rec_rows.append(dict(unit=u["unit"], role=u["role"], rank=rank, scene_id=sid,
                                 domain=by_id[sid]["domain"], pattern=pattern, palette=palette,
                                 assignment=assignment, variant_key=variant_key(v),
                                 tinted_sha256=tinted_cache[key], gray_sha256=gray_sha[sid]))
    LOG(f"tinted images: {len(tinted_cache)} unique (scene, variant) pairs; records: {len(rec_rows)}")

    # moving-dot and blank images for the Section 7 check
    dot_shas = []
    for r in range(8):
        for c in range(8):
            sha = store(moving_dot(r, c), dict(kind="moving_dot", scene_id="", domain="", split="",
                                               pattern="", palette="", assignment="", cell=r * 8 + c), "CHECK_MOVING_DOT")
            dot_shas.append(sha)
    blank = np.full((512, 512, 3), 255, dtype=np.uint8)
    blank_sha = store(blank, dict(kind="blank", scene_id="", domain="", split="", pattern="", palette="",
                                  assignment=""), "CHECK_MOVING_DOT")
    for sha in dot_shas + [blank_sha]:
        units_using[sha].add("CHECK_MOVING_DOT")

    for sha, row in images.items():
        row["units"] = ";".join(sorted(units_using[sha]))
        row.setdefault("cell", "")
    img_rows = sorted(images.values(), key=lambda r: (r["kind"], r["sha256"]))
    img_fields = ["sha256", "kind", "encode", "scene_id", "domain", "split", "pattern", "palette",
                  "assignment", "cell", "units"]
    write_csv(MANIFEST_DIR / "images.csv", img_rows, img_fields)
    write_csv(MANIFEST_DIR / "records.csv", rec_rows,
              ["unit", "role", "rank", "scene_id", "domain", "pattern", "palette", "assignment",
               "variant_key", "tinted_sha256", "gray_sha256"])

    # ------------------------------------------------------------------ conditions table + balance
    cond_rows = []
    for u in units:
        recs = [r for r in rec_rows if r["unit"] == u["unit"]]
        pats = Counter(r["pattern"] for r in recs)
        pals = Counter(r["palette"] for r in recs)
        asg = Counter(str(r["assignment"]) for r in recs)
        dom = Counter(r["domain"] for r in recs)
        cond_rows.append(dict(
            unit=u["unit"], condition=u["condition"], seed=u["seed"], param=u["param"], role=u["role"],
            n_scenes=len(set(u["scenes"])), n_records=len(recs),
            n_photo=dom.get("photo", 0), n_interface=dom.get("interface", 0), n_line=dom.get("line", 0),
            n_uniform_0_5=pats.get("uniform_0.5", 0), n_uniform_1_0=pats.get("uniform_1.0", 0),
            n_ramp_0_5=pats.get("ramp_0.5", 0), n_red_blue=pals.get("red_blue", 0),
            n_yellow_purple=pals.get("yellow_purple", 0), n_assign0=asg.get("0", 0), n_assign1=asg.get("1", 0),
            n_distinct_variants=len(set(r["variant_key"] for r in recs)),
        ))
    write_csv(MANIFEST_DIR / "conditions.csv", cond_rows)

    n_units_train = sum(1 for u in units if u["role"] == "train")
    rec_by_unit = Counter(r["unit"] for r in rec_rows)
    summary = {
        "n_units_train": n_units_train, "n_records_train_total": sum(rec_by_unit[u["unit"]] for u in units if u["role"] == "train"),
        "n_records_test": rec_by_unit["TEST"], "n_test_scenes": 200,
        "n_unique_train_scenes": len(train_scene_union), "n_gray_images": len(gray_sha),
        "n_unique_tinted_images": len(tinted_cache), "n_moving_dot_images": 64, "n_blank_images": 1,
        "n_images_to_encode_total": len(images),
        "n_images_by_kind": dict(Counter(r["kind"] for r in img_rows)),
        "tint_boxes": {k: list(v) for k, v in BOXES.items()}, "palettes_used": list(TINT_PALETTES),
        "patterns": list(PATTERNS),
    }
    LOG(f"summary: {summary['n_images_to_encode_total']} images to encode "
        f"({summary['n_images_by_kind']}); unique train scenes {summary['n_unique_train_scenes']}")
    update_receipt("conditions_and_images", summary)
    update_receipt_key("timing_s", "02_conditions_and_tint", round(time.time() - t0, 1))
    LOG("stage 02 done")


if __name__ == "__main__":
    main()
