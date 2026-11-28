"""Deduplicate near-identical images via perceptual hashing and create stratified 70/15/15 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data_download import IMAGE_EXTS, find_existing_raw_dir, resize_short_side
from src.utils import PROJECT_ROOT, get_splits_hash, load_config, set_seed


class UnionFind:
    """Disjoint-set data structure for grouping near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _inspect_and_resize_one(args: tuple[Path, Path, int]) -> dict[str, Any]:
    src_p, dst_p, short_side = args
    try:
        raw_bytes = src_p.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(src_p) as im:
            orig_w, orig_h = im.size
            rgb = im.convert("RGB")
            phash_hex = str(imagehash.phash(rgb))
            if not dst_p.exists():
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                resize_short_side(rgb, short_side=short_side).save(dst_p, format="JPEG", quality=95)
        return {
            "ok": True,
            "sha256": sha,
            "phash_u64": int(phash_hex, 16),
            "orig_width": orig_w,
            "orig_height": orig_h,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "src": str(src_p)}


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized bitcount for uint64 arrays using uint8 lookup."""
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    bytes_view = arr.view(np.uint8).reshape(arr.shape + (8,))
    return lut[bytes_view].sum(axis=-1, dtype=np.uint8)


def find_near_duplicate_groups(records: list[dict[str, Any]], threshold: int = 6) -> tuple[list[int], int, int]:
    """Group exact SHA256 duplicates globally and perceptual-hash near-duplicates within each class."""
    n = len(records)
    uf = UnionFind(n)

    # 1. Exact byte-level duplicates across the entire dataset
    sha_to_first: dict[str, int] = {}
    exact_dups = 0
    for idx, rec in enumerate(records):
        sha = rec["sha256"]
        if sha in sha_to_first:
            uf.union(sha_to_first[sha], idx)
            exact_dups += 1
        else:
            sha_to_first[sha] = idx

    # 2. Perceptual-hash near-duplicates within each class (vectorized XOR + popcount)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_class[rec["class_idx"]].append(idx)

    near_dup_edges = 0
    for cls_idx, indices in tqdm(by_class.items(), desc="Perceptual-hash dedup per class"):
        hashes = np.array([records[i]["phash_u64"] for i in indices], dtype=np.uint64)
        m = len(indices)
        for i in range(m - 1):
            xor_vals = hashes[i] ^ hashes[i + 1 :]
            dists = _popcount_u64(xor_vals)
            matches = np.nonzero(dists <= threshold)[0]
            for offset in matches:
                j = i + 1 + int(offset)
                uf.union(indices[i], indices[j])
                near_dup_edges += 1

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: gid for gid, r in enumerate(sorted(set(roots)))}
    group_ids = [unique_roots[r] for r in roots]
    return group_ids, exact_dups, near_dup_edges


def assign_group_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.Series:
    """Assign train/val/test per class while keeping every near-duplicate group strictly in one split."""
    rng = np.random.default_rng(seed)
    split_col = pd.Series(index=df.index, dtype="object")
    assigned_groups: dict[int, str] = {}

    # First assign any multi-class groups (if exact duplicates exist across classes) to train
    group_nclasses = df.groupby("group_id")["class_idx"].nunique()
    for gid in group_nclasses[group_nclasses > 1].index:
        idxs = df.index[df["group_id"] == gid].tolist()
        assigned_groups[int(gid)] = "train"
        split_col.loc[idxs] = "train"

    for cls_idx, cls_df in df.groupby("class_idx"):
        total_n = len(cls_df)
        target = {
            "train": round(total_n * train_ratio),
            "val": round(total_n * val_ratio),
        }
        target["test"] = max(1, total_n - target["train"] - target["val"])
        if target["val"] < 1 and total_n >= 3:
            target["val"] = 1
            target["train"] = total_n - target["val"] - target["test"]

        counts = {"train": 0, "val": 0, "test": 0}
        pending_groups = []
        for gid, gdf in cls_df.groupby("group_id"):
            gid_int = int(gid)
            if gid_int in assigned_groups:
                counts[assigned_groups[gid_int]] += len(gdf)
            else:
                pending_groups.append((gid_int, gdf.index.tolist(), len(gdf)))

        # Shuffle groups deterministically, then sort descending by size for balanced greedy packing
        perm = rng.permutation(len(pending_groups))
        pending_groups = [pending_groups[i] for i in perm]
        pending_groups.sort(key=lambda x: x[2], reverse=True)

        for gid_int, idxs, size in pending_groups:
            if counts["val"] == 0 and total_n >= 3 and len(pending_groups) >= 3:
                chosen = "val"
            elif counts["test"] == 0 and total_n >= 3 and len(pending_groups) >= 3:
                chosen = "test"
            else:
                deficits = {
                    s: (target[s] - counts[s]) / max(1, target[s])
                    for s in ("train", "val", "test")
                }
                chosen = max(deficits, key=deficits.get)
            counts[chosen] += size
            assigned_groups[gid_int] = chosen
            split_col.loc[idxs] = chosen

    return split_col


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate and build 70/15/15 splits.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))

    raw_dir = find_existing_raw_dir(cfg)
    if raw_dir is None:
        raise FileNotFoundError("Raw dataset directory not found. Run src/data_download.py first.")

    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    short_side = int(cfg["data"]["short_side_resize"])

    classes = sorted(d.name for d in raw_dir.iterdir() if d.is_dir())
    class_to_idx = {name: i for i, name in enumerate(classes)}

    scan_tasks: list[tuple[Path, Path, int]] = []
    meta_rows: list[tuple[str, str, int]] = []
    for cls_name in classes:
        cls_dir = raw_dir / cls_name
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTS:
                rel_path = f"{cls_name}/{img_path.name}"
                dst_path = processed_dir / cls_name / img_path.name
                scan_tasks.append((img_path, dst_path, short_side))
                meta_rows.append((rel_path, cls_name, class_to_idx[cls_name]))

    print(f"Inspecting, hashing, and pre-resizing {len(scan_tasks)} images across {len(classes)} classes...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(tqdm(ex.map(_inspect_and_resize_one, scan_tasks), total=len(scan_tasks), desc="Hash + resize"))

    valid_records: list[dict[str, Any]] = []
    corrupt_files: list[str] = []
    for (rel_path, cls_name, cls_idx), res in zip(meta_rows, results):
        if not res["ok"]:
            corrupt_files.append(res["src"])
            continue
        valid_records.append(
            {
                "rel_path": rel_path,
                "label": cls_name,
                "class_idx": cls_idx,
                "sha256": res["sha256"],
                "phash_u64": res["phash_u64"],
                "orig_width": res["orig_width"],
                "orig_height": res["orig_height"],
            }
        )

    threshold = int(cfg["data"]["phash_threshold"])
    group_ids, exact_dups, near_dup_edges = find_near_duplicate_groups(valid_records, threshold=threshold)
    for rec, gid in zip(valid_records, group_ids):
        rec["group_id"] = gid

    df = pd.DataFrame(valid_records)
    df["split"] = assign_group_stratified_splits(
        df,
        train_ratio=float(cfg["data"]["train_ratio"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        seed=int(cfg["project"]["seed"]),
    )

    cols = ["rel_path", "label", "class_idx", "group_id", "orig_width", "orig_height"]
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name][cols].reset_index(drop=True)
        sub.to_csv(splits_dir / f"{split_name}.csv", index=False)

    with (splits_dir / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    group_sizes = Counter(df["group_id"])
    multi_groups = sum(1 for g, c in group_sizes.items() if c > 1)
    images_in_dup_groups = sum(c for g, c in group_sizes.items() if c > 1)

    per_class = {}
    for cls_name in classes:
        cdf = df[df["label"] == cls_name]
        per_class[cls_name] = {
            "total": int(len(cdf)),
            "train": int((cdf["split"] == "train").sum()),
            "val": int((cdf["split"] == "val").sum()),
            "test": int((cdf["split"] == "test").sum()),
            "unique_groups": int(cdf["group_id"].nunique()),
        }

    # Verify zero group overlap across splits
    split_groups = {
        s: set(df[df["split"] == s]["group_id"].unique()) for s in ("train", "val", "test")
    }
    assert not (split_groups["train"] & split_groups["val"]), "Leakage: train & val share groups!"
    assert not (split_groups["train"] & split_groups["test"]), "Leakage: train & test share groups!"
    assert not (split_groups["val"] & split_groups["test"]), "Leakage: val & test share groups!"

    report = {
        "total_scanned": len(scan_tasks),
        "valid_images": int(len(df)),
        "corrupt_images": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "num_classes": len(classes),
        "phash_threshold": threshold,
        "exact_sha256_duplicate_images": exact_dups,
        "near_duplicate_pairs_within_threshold": near_dup_edges,
        "total_unique_groups": len(group_sizes),
        "multi_image_duplicate_groups": multi_groups,
        "images_inside_duplicate_groups": images_in_dup_groups,
        "split_counts": {
            "train": int((df["split"] == "train").sum()),
            "val": int((df["split"] == "val").sum()),
            "test": int((df["split"] == "test").sum()),
        },
        "splits_hash": get_splits_hash(splits_dir),
        "per_class": per_class,
    }
    with (splits_dir / "dedup_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Done! Valid={len(df)}, Corrupt={len(corrupt_files)}, "
        f"Multi-image dup groups={multi_groups} ({images_in_dup_groups} imgs), "
        f"Splits={report['split_counts']}, Hash={report['splits_hash']}"
    )


if __name__ == "__main__":
    main()
