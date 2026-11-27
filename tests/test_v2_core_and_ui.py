"""Automated Verification Suite for Retail Analytics v2 (Core Math, CUDA YOLO & Offscreen UI)."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PySide6 import QtCore, QtWidgets
from ultralytics import YOLO

from app.core.f1_engine import RawPoseActor, ShelfAnalyticsEngine
from app.core.filters import OneEuroAngleRad
from app.core.geometry import ShelfPlaneMapper
from app.core.store_schema import (
    build_default_preset,
    export_analytics_csv,
    load_store_config,
    save_store_config,
)
from app.core.synthetic_aisle import SyntheticAisleSimulator
from app.ui.main_window import MainWindow
from app.ui.theme import APP_QSS


ROOT = Path(__file__).resolve().parent.parent


def test_store_schema_roundtrip_and_presets(tmp_path: Path) -> None:
    for brand in ("7-Eleven", "99 Speedmart"):
        cfg = build_default_preset(brand)  # type: ignore[arg-type]
        out = tmp_path / f"{brand}.json"
        save_store_config(cfg, out)
        loaded = load_store_config(out)
        assert loaded.preset_brand == brand
        assert len(loaded.goods_dots) >= 8
        assert len(loaded.shelves[0].f1_quad_norm) == 4
        assert len(loaded.goods_dots[0].tags.all_tag_pairs()) == 3


def test_one_euro_angle_wraparound() -> None:
    filt = OneEuroAngleRad()
    a1 = filt.update(math.pi - 0.05, 0.0)
    a2 = filt.update(-math.pi + 0.05, 0.04)
    # Must stay near +/- pi, never averaging through 0.0 rad!
    assert abs(a1) > 2.8
    assert abs(a2) > 2.8


def test_shelf_homography_and_floor_bands() -> None:
    cfg = build_default_preset("7-Eleven")
    mapper = ShelfPlaneMapper(cfg.shelves[0], 1280, 720)
    assert mapper.h_img_to_cm is not None
    assert mapper.auto_placement_tier(0.40, 0.16) == "Top-Reach"
    assert mapper.auto_placement_tier(0.40, 0.29) == "Eye-Level"
    assert mapper.auto_placement_tier(0.40, 0.46) == "Waist-Level"
    assert mapper.auto_placement_tier(0.40, 0.62) == "Bottom-Shelf"

    assert mapper.classify_foot_depth(500.0, 555.0) == "REACH"
    assert mapper.classify_foot_depth(500.0, 705.0) in ("BROWSE", "FAR")
    assert 1.2 <= mapper.local_px_per_cm(500.0, 300.0) <= 12.0


def test_f1_engine_aruco_staff_gaze_ring_pickup_putback_and_handover(tmp_path: Path) -> None:
    cfg = build_default_preset("7-Eleven")
    cfg.f1_params.ring_fill_duration_s = 4.0
    engine = ShelfAnalyticsEngine(cfg)
    sim = SyntheticAisleSimulator(1280, 720)

    res = None
    # Simulate 22 seconds at 25 FPS (550 frames)
    for step in range(550):
        t = step * 0.04
        frame, actors = sim.next_frame(t, cfg)
        res = engine.process_frame(frame, actors, t)

    assert res is not None
    snap = res.analytics
    # Staff #901 with ArUco #7 must be filtered out of customer passersby
    assert snap.excluded_staff_count >= 1
    assert 901 not in engine._passersby_ids
    assert snap.passersby_count >= 3
    assert snap.lookers_count >= 2
    assert snap.engaged_count >= 1
    assert snap.pickups_count >= 2
    assert snap.putbacks_count >= 1
    assert len(snap.leaderboard) > 0

    csv_out = export_analytics_csv(snap, tmp_path / "report.csv")
    assert csv_out.exists() and csv_out.stat().st_size > 120

    # Test Occlusion State Handover: drop actor #101 briefly and respawn at same foot spot as #777
    mem_101 = engine._tracks.get(101)
    assert mem_101 is not None
    saved_foot = mem_101.foot_xy
    frame, _ = sim.next_frame(22.1, cfg)
    engine.process_frame(frame, [], 22.1)  # #101 temporarily occluded

    kp_xy = np.zeros((17, 2), dtype=np.float32)
    kp_cf = np.full((17,), 0.85, dtype=np.float32)
    kp_xy[5] = [saved_foot[0] - 24, saved_foot[1] - 190]
    kp_xy[6] = [saved_foot[0] + 24, saved_foot[1] - 190]
    kp_xy[15] = [saved_foot[0] - 12, saved_foot[1]]
    kp_xy[16] = [saved_foot[0] + 12, saved_foot[1]]
    respawn = RawPoseActor(
        track_id=777,
        bbox_xyxy=(saved_foot[0] - 35, saved_foot[1] - 240, saved_foot[0] + 35, saved_foot[1]),
        conf=0.9,
        keypoints_xy=kp_xy,
        keypoints_conf=kp_cf,
    )
    # Match shirt pixel color in torso region so HSV similarity passes
    x0, y0 = int(saved_foot[0] - 25), int(saved_foot[1] - 190)
    frame[max(0, y0) : max(0, y0 + 80), max(0, x0) : max(0, x0 + 50)] = (175, 125, 45)
    passers_before = len(engine._passersby_ids)
    engine.process_frame(frame, [respawn], 22.5)
    assert 777 in engine._tracks
    assert len(engine._passersby_ids) == passers_before  # Not double-counted!


def test_yolo11n_pose_cuda_single_frame_smoke() -> None:
    pose_pt = ROOT / "weights" / "yolo11n-pose.pt"
    assert pose_pt.exists()
    model = YOLO(str(pose_pt))
    sim = SyntheticAisleSimulator(640, 384)
    frame, _ = sim.next_frame(1.0, build_default_preset("7-Eleven"))
    use_half = torch.cuda.is_available()
    preds = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        conf=0.25,
        max_det=25,
        half=use_half,
        device=0 if use_half else "cpu",
        verbose=False,
    )
    assert len(preds) == 1


def test_pyside6_main_window_offscreen_end_to_end() -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setStyleSheet(APP_QSS)

    win = MainWindow()
    win.show()

    # Pump event loop ~500ms so worker emits live frames and UI renders
    deadline = time.perf_counter() + 0.55
    while time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(0.02)

    assert win.tab1.canvas._qimage is not None
    # Switch across Tab 2 (Coming Soon) and Tab 3 (Coming Soon) and back
    win.btn_tab2.click()
    app.processEvents()
    assert win.stack.currentIndex() == 1

    win.btn_tab3.click()
    app.processEvents()
    assert win.stack.currentIndex() == 2

    win.btn_tab1.click()
    app.processEvents()
    assert win.stack.currentIndex() == 0

    # Switch Store Preset 7-Eleven -> 99 Speedmart -> 7-Eleven
    win.preset_combo.setCurrentText("99 Speedmart")
    app.processEvents()
    assert win.config.preset_brand == "99 Speedmart"

    win.preset_combo.setCurrentText("7-Eleven")
    app.processEvents()
    assert win.config.preset_brand == "7-Eleven"

    # Exercise QPainter offscreen grab
    shot = win.grab()
    assert not shot.isNull()

    win.close()
    app.processEvents()
    assert not win.worker.isRunning()
