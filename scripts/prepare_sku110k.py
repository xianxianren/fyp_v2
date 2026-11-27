"""Organize extracted `SKU110K_fixed` into `datasets/f1_sku110k/` and convert CSV boxes to YOLO format."""

from __future__ import annotations

import csv
import shutil
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "SKU110K_fixed"
DST_DIR = ROOT / "datasets" / "f1_sku110k"


def move_files() -> None:
    for split in ("train", "val", "test"):
        (DST_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    src_imgs = SRC_DIR / "images"
    if src_imgs.exists():
        moved = 0
        for jpg in src_imgs.glob("*.jpg"):
            name = jpg.name
            if name.startswith("train_"):
                split = "train"
            elif name.startswith("val_"):
                split = "val"
            elif name.startswith("test_"):
                split = "test"
            else:
                continue
            target = DST_DIR / "images" / split / name
            if not target.exists():
                jpg.replace(target)
                moved += 1
        print(f"[Move] Moved {moved} images into {DST_DIR / 'images'}")

    src_ann = SRC_DIR / "annotations"
    dst_ann = DST_DIR / "annotations"
    if src_ann.exists():
        dst_ann.mkdir(parents=True, exist_ok=True)
        for csv_file in src_ann.glob("*.csv"):
            target_csv = dst_ann / csv_file.name
            if not target_csv.exists():
                csv_file.replace(target_csv)
        print(f"[Move] Moved CSV annotations into {dst_ann}")

    # Clean up empty SKU110K_fixed directory shell if no files remain inside
    if SRC_DIR.exists():
        remaining = [p for p in SRC_DIR.rglob("*") if p.is_file()]
        if not remaining:
            shutil.rmtree(SRC_DIR)
            print(f"[Cleanup] Removed empty folder {SRC_DIR}")
        else:
            print(f"[Info] Kept {SRC_DIR} ({len(remaining)} remaining files)")


def convert_split_csv(split: str) -> tuple[int, int, int]:
    csv_path = DST_DIR / "annotations" / f"annotations_{split}.csv"
    img_dir = DST_DIR / "images" / split
    lbl_dir = DST_DIR / "labels" / split

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing annotation CSV: {csv_path}")

    grouped: dict[str, list[str]] = defaultdict(list)
    skipped_boxes = 0
    valid_boxes = 0

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) < 8:
                continue
            img_name = row[0].strip()
            try:
                x1 = float(row[1])
                y1 = float(row[2])
                x2 = float(row[3])
                y2 = float(row[4])
                img_w = float(row[6])
                img_h = float(row[7])
            except ValueError:
                skipped_boxes += 1
                continue

            if img_w <= 1.0 or img_h <= 1.0:
                skipped_boxes += 1
                continue

            # Clamp pixel coordinates strictly within [0, img_w] x [0, img_h]
            x1_c = max(0.0, min(img_w, x1))
            y1_c = max(0.0, min(img_h, y1))
            x2_c = max(0.0, min(img_w, x2))
            y2_c = max(0.0, min(img_h, y2))

            bw = (x2_c - x1_c) / img_w
            bh = (y2_c - y1_c) / img_h
            if bw <= 1e-4 or bh <= 1e-4:
                skipped_boxes += 1
                continue

            cx = max(0.0, min(1.0, (0.5 * (x1_c + x2_c)) / img_w))
            cy = max(0.0, min(1.0, (0.5 * (y1_c + y2_c)) / img_h))
            bw = min(1.0, bw)
            bh = min(1.0, bh)

            grouped[img_name].append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            valid_boxes += 1

    written_files = 0
    for img_name, lines in grouped.items():
        if not (img_dir / img_name).exists():
            continue
        txt_path = (lbl_dir / img_name).with_suffix(".txt")
        txt_path.write_text("".join(lines), encoding="utf-8")
        written_files += 1

    return (written_files, valid_boxes, skipped_boxes)


def main() -> None:
    t0 = time.perf_counter()
    move_files()
    for split in ("train", "val", "test"):
        n_files, n_boxes, n_skip = convert_split_csv(split)
        n_imgs = len(list((DST_DIR / "images" / split).glob("*.jpg")))
        print(
            f"[{split.upper():5s}] images={n_imgs:5d} | label_files={n_files:5d} | "
            f"boxes={n_boxes:8d} | clamped/skipped={n_skip:4d}"
        )
    print(f"[Done] Prepared SKU-110K in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
