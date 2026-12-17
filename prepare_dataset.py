"""Dataset preparation and splitting utility for FreshVision AI.

Supports organizing a raw downloaded Kaggle fruit/vegetable dataset into:
    dataset/
      train/<class_name>/
      validation/<class_name>/
      test/<class_name>/

Usage:
    python prepare_dataset.py --source path/to/raw_dataset
    python prepare_dataset.py --source path/to/raw_dataset --val-ratio 0.15 --test-ratio 0.15
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import stat
import sys
import time
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from utils.helpers import ALLOWED_EXTENSIONS, DATASET_DIR

CLASS_NAME_ALIASES: dict[str, str] = {
    "freshpatato": "freshpotato",
    "rottenpatato": "rottenpotato",
    "freshtamto": "freshtomato",
    "rottentamto": "rottentomato",
    "freshbittergroud": "freshbittergourd",
    "rottenbittergroud": "rottenbittergourd",
}


def canonical_class_name(raw_name: str) -> str:
    """Normalize known Kaggle dataset folder typos into canonical class names."""
    return CLASS_NAME_ALIASES.get(raw_name.strip().lower(), raw_name)


def is_valid_image(path: Path) -> bool:
    """Return True if path is a readable, non-corrupted JPG/PNG image."""
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def collect_class_folders(source_dir: Path) -> dict[str, list[Path]]:
    """Collect valid image paths grouped by class name.

    Handles both:
    - Flat class folders: source/<class_name>/*.jpg
    - Pre-split Train/Test folders: source/Train/<class_name>/*.jpg, source/Test/<class_name>/*.jpg
    """
    class_files: dict[str, list[Path]] = {}
    subdirs = [d for d in source_dir.iterdir() if d.is_dir()]
    split_names = {"train", "training", "val", "validation", "test", "testing"}

    if subdirs and all(d.name.lower() in split_names for d in subdirs):
        candidate_roots = subdirs
    else:
        candidate_roots = [source_dir]

    for root in candidate_roots:
        for class_dir in sorted(root.iterdir()):
            if not class_dir.is_dir():
                continue
            valid_imgs = [
                p for p in class_dir.rglob("*") if p.is_file() and is_valid_image(p)
            ]
            if valid_imgs:
                norm_name = canonical_class_name(class_dir.name)
                class_files.setdefault(norm_name, []).extend(valid_imgs)

    return class_files


def _handle_remove_readonly(func, path: str, exc_info) -> None:
    """Clear Windows/OneDrive ReadOnly attribute and retry deletion on PermissionError."""
    for attempt in range(3):
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            func(path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.15)


def _clear_directory_tree(target: Path) -> None:
    """Remove all files and subdirectories under target, handling ReadOnly attributes."""
    if sys.version_info >= (3, 12):
        def _onexc(func, path, exc):
            _handle_remove_readonly(func, path, exc)

        shutil.rmtree(target, onexc=_onexc)
    else:
        shutil.rmtree(target, onerror=_handle_remove_readonly)


def prepare_dataset(
    source_dir: Path,
    dest_dir: Path = DATASET_DIR,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    clear_existing: bool = False,
) -> dict[str, dict[str, int]]:
    """Split valid images from source_dir into train, validation, and test folders."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {source_dir}")
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("val_ratio + test_ratio must be less than 0.8.")

    class_files = collect_class_folders(source_dir)
    if not class_files:
        raise RuntimeError(
            f"No valid class folders with JPG/PNG images found in: {source_dir}"
        )

    if clear_existing:
        for split in ("train", "validation", "test"):
            split_path = dest_dir / split
            if split_path.exists():
                for child in split_path.iterdir():
                    if child.is_dir():
                        _clear_directory_tree(child)
                    else:
                        os.chmod(child, stat.S_IWRITE | stat.S_IREAD)
                        child.unlink()

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {}

    for class_name, files in sorted(class_files.items()):
        unique_files = list(dict.fromkeys(files))
        rng.shuffle(unique_files)
        total = len(unique_files)
        if total < 3:
            print(f"[WARN] Skipping class '{class_name}': only {total} valid images found.")
            continue

        n_test = max(1, int(total * test_ratio))
        n_val = max(1, int(total * val_ratio))
        n_train = total - n_val - n_test
        if n_train < 1:
            n_train = max(1, total - 2)
            n_val = 1
            n_test = total - n_train - n_val

        splits = {
            "train": unique_files[:n_train],
            "validation": unique_files[n_train : n_train + n_val],
            "test": unique_files[n_train + n_val :],
        }

        summary[class_name] = {}
        for split_name, split_files in splits.items():
            target_folder = dest_dir / split_name / class_name
            target_folder.mkdir(parents=True, exist_ok=True)
            for idx, src_path in enumerate(split_files):
                dest_name = f"{class_name}_{split_name}_{idx:05d}{src_path.suffix.lower()}"
                shutil.copy2(src_path, target_folder / dest_name)
            summary[class_name][split_name] = len(split_files)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FreshVision AI dataset splits.")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to raw downloaded Kaggle dataset folder.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DATASET_DIR,
        help="Destination dataset folder (default: FreshVision_AI/dataset).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing train/validation/test directories before copying.",
    )
    args = parser.parse_args()

    summary = prepare_dataset(
        source_dir=args.source,
        dest_dir=args.dest,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        clear_existing=args.clear,
    )

    print("\nDataset preparation complete:")
    for cls_name, counts in summary.items():
        print(
            f"  - {cls_name}: train={counts['train']}, "
            f"validation={counts['validation']}, test={counts['test']}"
        )


if __name__ == "__main__":
    main()
