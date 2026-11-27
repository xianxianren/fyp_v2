# Dual-Perspective Retail Visual Attention, Interaction & Spatial Analytics System (`v2`)

Standalone PySide6 + CUDA YOLO desktop application built for convenience stores (**7-Eleven**, **99 Speedmart**).

## Quick Start

Double-click `run_app.bat` or run:

```powershell
..\v1\.venv\Scripts\python.exe main.py
```

By default, **Tab 1 (`1. Shelf Gaze & Tags`)** launches immediately in a live 25-FPS **Synthetic Convenience-Store Aisle Demo** exercising the full Function 1 pipeline (ArUco `#7` staff badge detection, 3-Tier Gaze Cone / Shelf Spotlight, White-Dot circular progress rings, Virtual-Palm `PICK-UP` & `PUT-BACK` actions, and the AES 4-Quadrant Leaderboard). Use the **Source** selector on the bottom transport bar to switch to any `.mp4` video, Webcam (`0`), or RTSP stream with live CUDA FP16 `yolo11n-pose.pt` + BoT-SORT tracking.

## Folder Structure

- `main.py` / `run_app.bat` — Application entry point & launcher
- `app/core/` — Unified `store_schema.py`, 1-Euro filters, 4-Corner Shelf Homography & Floor Depth Strips, ArUco + Torso-HSV Staff Filter, Function 1 analytics engine, and `Queue(maxsize=1)` GPU worker
- `app/ui/` — Minimalist flat dense PySide6 workspace (`#0F1115` / `#161920` / `#1E222B`, 1px `#2A2E37` borders), interactive video canvas, Tab 1 analytics sidebar, and `Coming Soon` placeholders for Tab 2 & Tab 3
- `datasets/` — Ready-to-populate training folder `f1_sku110k/` for Function 1 (see `datasets/README.md`)
- `weights/` — `yolo11n-pose.pt` (ready) + drop-in slot for `f1_shelf_items.pt`
- `configs/` — Unified JSON store presets (`store_7eleven.json`, `store_99speedmart.json`)
- `exports/` — Generated CSV and PNG reports
- `scripts/` — SKU-110K YOLO training script (`train_f1_models.py`)
- `tests/` — Automated verification suite for core math, schema sync, and headless UI startup
