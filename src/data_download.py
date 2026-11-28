"""Download (or extract/verify) FreshWaterFishBD-28 and pre-resize to data/processed/."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from tqdm import tqdm

from src.utils import PROJECT_ROOT, load_config

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/97vrvc5bf2"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resize_short_side(img: Image.Image, short_side: int = 256) -> Image.Image:
    """Resize PIL RGB image so its shorter side equals short_side (preserving aspect ratio)."""
    w, h = img.size
    if min(w, h) == short_side:
        return img
    if w <= h:
        new_w = short_side
        new_h = max(1, round(h * (short_side / w)))
    else:
        new_h = short_side
        new_w = max(1, round(w * (short_side / h)))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def find_existing_raw_dir(cfg: dict[str, Any]) -> Path | None:
    """Locate an already extracted FreshWaterFishBD class directory if present."""
    candidates = [
        PROJECT_ROOT / cfg["paths"]["raw_dataset_dir"],
        PROJECT_ROOT / "data" / "raw" / "FreshWaterFishBD",
        PROJECT_ROOT / "data" / "raw",
    ]
    for cand in candidates:
        if cand.is_dir():
            subdirs = [d for d in cand.iterdir() if d.is_dir()]
            if len(subdirs) == 28:
                return cand
    return None


def extract_local_zip(zip_path: Path, raw_dir: Path) -> Path:
    """Extract a locally placed Mendeley zip archive into data/raw/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {raw_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    for p in raw_dir.rglob("*"):
        if p.is_dir() and len([d for d in p.iterdir() if d.is_dir()]) == 28:
            return p
    raise RuntimeError(f"Could not find 28 species folders inside extracted {raw_dir}")


def download_from_mendeley(raw_dir: Path, max_workers: int = 8) -> Path:
    """Download FreshWaterFishBD-28 files from Mendeley Data public API."""
    print(f"Querying Mendeley Data API: {MENDELEY_API_URL}")
    resp = requests.get(MENDELEY_API_URL, timeout=30)
    resp.raise_for_status()
    meta = resp.json()

    # Build folder_id -> class name mapping from links/folders if available, else infer from filename prefix.
    files = meta.get("files", [])
    if not files:
        raise RuntimeError("No files returned by Mendeley API; place the dataset zip in data/raw/ manually.")

    raw_dir.mkdir(parents=True, exist_ok=True)

    def _download_one(fmeta: dict[str, Any]) -> None:
        fname = fmeta["filename"]
        url = fmeta["content_details"]["download_url"]
        # Infer species folder name from folder metadata or prefix
        cls_name = fmeta.get("folder_name") or "".join(ch for ch in Path(fname).stem if not ch.isdigit()).strip()
        out_dir = raw_dir / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / fname
        if out_path.exists() and out_path.stat().st_size == fmeta.get("size", -1):
            return
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        out_path.write_bytes(r.content)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(tqdm(ex.map(_download_one, files), total=len(files), desc="Downloading Mendeley files"))
    return raw_dir


def preresize_dataset(src_dir: Path, dst_dir: Path, short_side: int = 256, max_workers: int = 8) -> tuple[int, int]:
    """Pre-resize all valid images into dst_dir/<class>/<filename>. Returns (ok_count, corrupt_count)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Path, Path]] = []
    for cls_dir in sorted(d for d in src_dir.iterdir() if d.is_dir()):
        out_cls = dst_dir / cls_dir.name
        out_cls.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTS:
                tasks.append((img_path, out_cls / img_path.name))

    def _process(pair: tuple[Path, Path]) -> bool:
        src_p, dst_p = pair
        if dst_p.exists():
            return True
        try:
            with Image.open(src_p) as im:
                rgb = im.convert("RGB")
                resized = resize_short_side(rgb, short_side=short_side)
                resized.save(dst_p, format="JPEG", quality=95)
            return True
        except Exception:
            return False

    ok = 0
    bad = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for success in tqdm(ex.map(_process, tasks), total=len(tasks), desc="Pre-resizing images"):
            if success:
                ok += 1
            else:
                bad += 1
    return ok, bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and pre-resize FreshWaterFishBD-28.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--zip-path", default=None, help="Optional path to local Mendeley zip archive")
    parser.add_argument("--delete-raw", action="store_true", help="Delete data/raw after pre-resizing")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    short_side = int(cfg["data"]["short_side_resize"])

    src_dir = find_existing_raw_dir(cfg)
    if src_dir is None:
        zip_candidates = [Path(args.zip_path)] if args.zip_path else list(PROJECT_ROOT.glob("*.zip")) + list((PROJECT_ROOT / "data").glob("*.zip"))
        if zip_candidates and zip_candidates[0].exists():
            src_dir = extract_local_zip(zip_candidates[0], PROJECT_ROOT / "data" / "raw")
        else:
            src_dir = download_from_mendeley(PROJECT_ROOT / "data" / "raw" / "FreshWaterFishBD")

    print(f"Using raw dataset at: {src_dir}")
    ok, bad = preresize_dataset(src_dir, processed_dir, short_side=short_side, max_workers=os.cpu_count() or 6)
    print(f"Pre-resized {ok} images into {processed_dir} (corrupt/skipped: {bad}).")

    if args.delete_raw and (PROJECT_ROOT / "data" / "raw").exists():
        shutil.rmtree(PROJECT_ROOT / "data" / "raw")
        print("Deleted data/raw to save disk space.")


if __name__ == "__main__":
    main()
