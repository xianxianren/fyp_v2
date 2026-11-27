"""Train Function 1 custom SKU-110K YOLO weight (`weights/f1_shelf_items.pt`) for White-Dot Auto-Detection.

Tuned by default for a 4 GB VRAM Laptop GPU (RTX 3050) on Windows (`workers=2`, `batch=4`, `imgsz=640`,
`amp=True`), and automatically syncs `best.pt` -> `weights/f1_shelf_items.pt` after every improved epoch.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Function 1 Shelf Item Detector (SKU-110K).")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs (default: 25).")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.37,
        help="Fraction of 8,219 train images to use per run (0.37 ~= 3,040 images / ~445k boxes; 1.0 = full).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (640 fits 4GB VRAM safely).")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (nbs=64 grad accumulation auto-applied).")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (2 avoids WinError 1455 on Windows).")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience.")
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu'.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from last.pt.")
    args = parser.parse_args()

    data_yaml = ROOT / "datasets" / "f1_sku110k" / "f1_sku110k.yaml"
    weights_dir = ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_weight = weights_dir / "f1_shelf_items.pt"
    base_pt = weights_dir / "yolo11n.pt"
    last_ckpt = ROOT / "runs" / "f1_shelf_items" / "weights" / "last.pt"

    if args.resume and last_ckpt.exists():
        model = YOLO(str(last_ckpt))
    else:
        model = YOLO(str(base_pt) if base_pt.exists() else "yolo11n.pt")

    last_best_mtime = 0.0

    def _sync_best_weight(trainer) -> None:
        nonlocal last_best_mtime
        try:
            best_path = Path(getattr(trainer, "best", ""))
            if best_path.is_file():
                mtime = best_path.stat().st_mtime
                if mtime > last_best_mtime:
                    shutil.copy2(best_path, out_weight)
                    last_best_mtime = mtime
                    print(f"[Auto-Sync] Updated {out_weight} from {best_path}")
        except Exception as exc:
            print(f"[Auto-Sync Warning] {exc}")

    model.add_callback("on_fit_epoch_end", _sync_best_weight)

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        fraction=args.fraction,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        amp=True,
        cache=False,
        exist_ok=True,
        device=args.device,
        project=str(ROOT / "runs"),
        name="f1_shelf_items",
        resume=args.resume,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, out_weight)
        print(f"[Completed] Final trained weight saved -> {out_weight}")


if __name__ == "__main__":
    main()
