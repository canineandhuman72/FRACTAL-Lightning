#!/usr/bin/env python3
"""Stage 01: base scenes (Section 4).

- 1,250 COCO 2017 val photos (seeded sample), center-cropped to square, resized to 512 with LANCZOS.
- 150 synthetic interface images and 150 synthetic line-art images, drawn with PIL from seeded RNGs.
- Scene-level split: test = 200 scenes (160 photo, 20 interface, 20 line-art); pool = the other 1,350.

Outputs: manifests/scenes.csv, data/images/<sha256>.png (base scenes), receipt.json [stimuli, coco].
Images stay in data/ (git-ignored). Research use only, per Section 4.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA_DIR, IMG_DIR, MANIFEST_DIR, StageLog, rng_for, seed_everything,  # noqa: E402
                    sha256_array, sha256_file, update_receipt, update_receipt_key, write_csv)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

LOG = StageLog("01_stimuli")
COCO_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_DIR = DATA_DIR / "coco"
COCO_ZIP = COCO_DIR / "val2017.zip"
PHOTO_DIR = COCO_DIR / "selected"
N_PHOTOS, N_UI, N_LINE = 1250, 150, 150
TEST_COUNTS = {"photo": 160, "interface": 20, "line": 20}
FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/usr/share/fonts/dejavu/DejaVuSans.ttf"]
WORDS = ["Submit", "Cancel", "Settings", "Search", "Log in", "Next", "Save", "Profile", "Help", "Menu",
         "Home", "Open", "Close", "Continue", "Download", "Share", "Edit", "Delete", "Account", "Inbox",
         "Cart", "Checkout", "Sign up", "Back", "Filter", "Refresh", "Upload", "Details"]


def download_coco() -> None:
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    if COCO_ZIP.exists() and COCO_ZIP.stat().st_size > 700_000_000:
        LOG(f"COCO zip present: {COCO_ZIP.stat().st_size / 1e6:.1f} MB")
        return
    tmp = COCO_ZIP.with_name("val2017.zip.part")
    LOG(f"downloading {COCO_URL}")
    req = urllib.request.Request(COCO_URL, headers={"User-Agent": "wormhole-v2-research/1.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, COCO_ZIP)
    LOG(f"downloaded {COCO_ZIP.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s")


def compose_square(im: Image.Image) -> np.ndarray:
    """Section 3/4: center-crop to square, then resize to 512 x 512 with LANCZOS, RGB."""
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((512, 512), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def pick_font():
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p, lambda size: ImageFont.truetype(p, size)
    return "PIL default (ImageFont.load_default)", lambda size: ImageFont.load_default(size=size)


def pt(rng) -> tuple[int, int]:
    return int(rng.integers(8, 504)), int(rng.integers(8, 504))


def draw_interface(i: int, font_of) -> np.ndarray:
    rng = rng_for("interface", i)
    dark = bool(rng.integers(0, 2))
    bg = tuple(int(v) for v in (rng.integers(18, 70, 3) if dark else rng.integers(200, 256, 3)))
    img = Image.new("RGB", (512, 512), bg)
    d = ImageDraw.Draw(img)
    ink = (240, 240, 240) if dark else (30, 30, 30)
    n_rect = int(rng.integers(3, 9))                        # 3..8 cards and buttons
    for _ in range(n_rect):
        is_button = bool(rng.integers(0, 2))
        w = int(rng.integers(90, 260))
        h = int(rng.integers(30, 70)) if is_button else int(rng.integers(70, 180))
        x0 = int(rng.integers(10, 512 - w - 10))
        y0 = int(rng.integers(10, 512 - h - 10))
        box = [x0, y0, x0 + w, y0 + h]
        if is_button:
            fill = tuple(int(v) for v in rng.integers(40, 256, 3))
            d.rounded_rectangle(box, radius=10, fill=fill)
            label = WORDS[int(rng.integers(len(WORDS)))]
            font = font_of(20)
            tw = d.textlength(label, font=font)
            lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
            d.text((x0 + (w - tw) / 2, y0 + h / 2 - 11), label,
                   fill=(255, 255, 255) if lum < 140 else (20, 20, 20), font=font)
        else:
            card_fill = (255, 255, 255) if not dark else (45, 45, 52)
            d.rounded_rectangle(box, radius=12, fill=card_fill, outline=(160, 160, 160), width=2)
            d.text((x0 + 14, y0 + 12), WORDS[int(rng.integers(len(WORDS)))], fill=ink, font=font_of(18))
    for _ in range(int(rng.integers(1, 4))):                # short text strings
        d.text(pt(rng), WORDS[int(rng.integers(len(WORDS)))], fill=ink, font=font_of(int(rng.integers(14, 26))))
    for _ in range(int(rng.integers(0, 3))):                # a few circles
        cx, cy = pt(rng)
        r = int(rng.integers(15, 45))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(v) for v in rng.integers(60, 256, 3)))
    for _ in range(int(rng.integers(0, 3))):                # a few triangles
        pts = [pt(rng) for _ in range(3)]
        d.polygon(pts, fill=tuple(int(v) for v in rng.integers(60, 256, 3)))
    return np.asarray(img, dtype=np.uint8)


def draw_lineart(i: int) -> np.ndarray:
    rng = rng_for("lineart", i)
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    d = ImageDraw.Draw(img)
    black = (0, 0, 0)
    for _ in range(int(rng.integers(5, 16))):              # 5..15 strokes and shapes
        kind = int(rng.integers(0, 4))                     # 0 line, 1 arc, 2 open polyline, 3 closed polygon
        w = int(rng.integers(3, 9))
        if kind == 0:
            d.line([pt(rng), pt(rng)], fill=black, width=w)
        elif kind == 1:
            (ax, ay), (bx, by) = pt(rng), pt(rng)
            bbox = [min(ax, bx), min(ay, by), max(ax, bx) + 1, max(ay, by) + 1]
            start = float(rng.uniform(0, 360))
            d.arc(bbox, start, start + float(rng.uniform(60, 300)), fill=black, width=w)
        elif kind == 2:
            pts = [pt(rng) for _ in range(int(rng.integers(3, 7)))]
            d.line(pts, fill=black, width=w, joint="curve")
        else:
            pts = [pt(rng) for _ in range(int(rng.integers(3, 7)))]
            d.line(pts + [pts[0]], fill=black, width=w, joint="curve")
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    t0 = time.time()
    seed_everything()
    download_coco()
    with zipfile.ZipFile(COCO_ZIP) as z:
        names = sorted(n for n in z.namelist() if n.startswith("val2017/") and n.endswith(".jpg"))
        assert len(names) == 5000, f"expected 5000 val2017 jpgs, found {len(names)}"
        sel_idx = np.sort(rng_for("photo_sample").choice(len(names), size=N_PHOTOS, replace=False))
        selected = [names[i] for i in sel_idx]
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        for n in selected:
            out = PHOTO_DIR / Path(n).name
            if not out.exists():
                out.write_bytes(z.read(n))
    LOG(f"COCO val2017: 5000 jpgs; selected {len(selected)} with seed; first {selected[0]}")

    font_name, font_of = pick_font()
    LOG(f"font for synthetic text: {font_name}")

    scenes = []   # dicts for scenes.csv
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    def save_base(arr: np.ndarray) -> str:
        sha = sha256_array(arr)
        p = IMG_DIR / f"{sha}.png"
        if not p.exists():
            Image.fromarray(arr, "RGB").save(p, format="PNG", compress_level=6)
        back = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        assert sha256_array(back) == sha, "PNG round-trip changed pixels"
        return sha

    for n in selected:
        coco_id = int(Path(n).stem)
        with Image.open(PHOTO_DIR / Path(n).name) as im:
            arr = compose_square(im)
            w, h = im.size
        scenes.append({"scene_id": f"photo_{coco_id:012d}", "domain": "photo", "split": "",
                       "source": f"COCO val2017 {Path(n).name} (original {w}x{h})",
                       "base_sha256": save_base(arr), "width": 512, "height": 512})
    for i in range(N_UI):
        arr = draw_interface(i, font_of)
        scenes.append({"scene_id": f"ui_{i:03d}", "domain": "interface", "split": "",
                       "source": f"synthetic interface, rng_for('interface', {i})",
                       "base_sha256": save_base(arr), "width": 512, "height": 512})
    for i in range(N_LINE):
        arr = draw_lineart(i)
        scenes.append({"scene_id": f"line_{i:03d}", "domain": "line", "split": "",
                       "source": f"synthetic line-art, rng_for('lineart', {i})",
                       "base_sha256": save_base(arr), "width": 512, "height": 512})
    assert len(scenes) == 1550, len(scenes)
    assert len({s["scene_id"] for s in scenes}) == 1550
    assert len({s["base_sha256"] for s in scenes}) == 1550, "duplicate base images"

    # scene-level split (Section 4): test first, then pool. Split is drawn per domain from a seeded permutation.
    for dom in ("photo", "interface", "line"):
        ids = [s for s in scenes if s["domain"] == dom]
        perm = rng_for("split", dom).permutation(len(ids))
        n_test = TEST_COUNTS[dom]
        for rank, j in enumerate(perm):
            ids[j]["split"] = "test" if rank < n_test else "pool"

    counts = {}
    for dom in ("photo", "interface", "line"):
        for sp in ("test", "pool"):
            counts[f"{dom}_{sp}"] = sum(1 for s in scenes if s["domain"] == dom and s["split"] == sp)
    assert counts == {"photo_test": 160, "photo_pool": 1090, "interface_test": 20, "interface_pool": 130,
                      "line_test": 20, "line_pool": 130}, counts
    assert sum(1 for s in scenes if s["split"] == "test") == 200

    write_csv(MANIFEST_DIR / "scenes.csv", scenes,
              ["scene_id", "domain", "split", "source", "base_sha256", "width", "height"])
    LOG(f"scenes: 1550 base scenes; split counts {counts}")
    update_receipt("stimuli", {
        "n_scenes": 1550, "split_counts": counts, "font": font_name,
        "photo_sampling": "numpy default_rng(SeedSequence([20261201, crc32('photo_sample')])).choice(5000, 1250, replace=False)",
        "crop_resize": "center square crop (min side), resize to 512x512 with PIL LANCZOS, RGB uint8",
        "hash": "SHA-256 of raw uint8 (512,512,3) C-order buffer",
    })
    update_receipt("coco", {"url": COCO_URL, "zip_bytes": COCO_ZIP.stat().st_size,
                            "zip_sha256": sha256_file(COCO_ZIP), "n_val2017_images": 5000,
                            "n_selected": len(selected), "use": "research only; images kept local (data/, git-ignored)"})
    update_receipt_key("timing_s", "01_stimuli", round(time.time() - t0, 1))
    LOG("stage 01 done")


if __name__ == "__main__":
    main()
