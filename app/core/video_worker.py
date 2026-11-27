"""Threaded Video Decoder + Queue(maxsize=1) GPU YOLO Pose & 0.5Hz Context Worker (Safeguard 1)."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PySide6 import QtCore
from ultralytics import YOLO

from app.core.f1_engine import FrameProcessResult, RawPoseActor, ShelfAnalyticsEngine
from app.core.geometry import ShelfPlaneMapper
from app.core.store_schema import ElementTags, GoodsDot, StoreConfig
from app.core.synthetic_aisle import SyntheticAisleSimulator


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"


class F1VideoWorker(QtCore.QThread):
    """Decouples frame capture (`Queue(maxsize=1)`) from CUDA FP16 inference + Function 1 analytics."""

    frame_ready = QtCore.Signal(object, object, float, str)  # (frame_bgr, FrameProcessResult, fps, device_label)
    status_message = QtCore.Signal(str)

    def __init__(self, engine: ShelfAnalyticsEngine, source: str = "synthetic://aisle_demo") -> None:
        super().__init__()
        self.engine = engine
        self.source = source
        self._running = False
        self._paused = False
        self._frame_queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._last_raw_frame: np.ndarray | None = None
        self._last_raw_actors: list[RawPoseActor] = []

        self._pose_model: YOLO | None = None
        self._device_str = "CUDA FP16" if torch.cuda.is_available() else "CPU FP32"
        self._use_half = torch.cuda.is_available()

    @property
    def paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def change_source(self, new_source: str) -> None:
        was_running = self.isRunning()
        if was_running:
            self.stop_worker()
        self.source = new_source
        self.engine.reset_session()
        if was_running:
            self.start()

    def latest_frame_and_actors(self) -> tuple[np.ndarray | None, list[RawPoseActor]]:
        with self._lock:
            frame_copy = self._last_raw_frame.copy() if self._last_raw_frame is not None else None
            return (frame_copy, list(self._last_raw_actors))

    def stop_worker(self) -> None:
        self._running = False
        self.wait(3000)

    def _ensure_models_loaded(self) -> None:
        if self._pose_model is None:
            pose_pt = WEIGHTS_DIR / "yolo11n-pose.pt"
            model_arg = str(pose_pt) if pose_pt.exists() else "yolo11n-pose.pt"
            self._pose_model = YOLO(model_arg)

    def auto_detect_shelf_dots(self, config: StoreConfig) -> tuple[list[GoodsDot], str]:
        """1-Click Setup helper: run custom `f1_shelf_items.pt` on latest clean frame to place White Dots."""
        frame, _ = self.latest_frame_and_actors()
        if frame is None:
            return ([], "No active video frame available yet.")

        shelf_pt = WEIGHTS_DIR / "f1_shelf_items.pt"
        if not shelf_pt.exists():
            return (
                [],
                "weights/f1_shelf_items.pt not found yet. Train SKU-110K with scripts/train_f1_models.py "
                "or use '+ Goods Dot' on the transport bar.",
            )

        model = YOLO(str(shelf_pt))
        h, w = frame.shape[:2]
        shelf = config.shelves[0] if config.shelves else None
        mapper = ShelfPlaneMapper(shelf, w, h)

        preds = model.predict(
            frame,
            conf=0.32,
            imgsz=960,
            quantize="fp16" if self._use_half else None,
            device=0 if self._use_half else "cpu",
            verbose=False,
        )
        new_dots: list[GoodsDot] = []
        if preds and preds[0].boxes is not None:
            xyxy = preds[0].boxes.xyxy.detach().cpu().numpy()
            for idx, box in enumerate(xyxy[:120]):
                cx = float(0.5 * (box[0] + box[2])) / w
                cy = float(0.5 * (box[1] + box[3])) / h
                if mapper.quad_px is not None:
                    inside = cv2.pointPolygonTest(mapper.quad_px, (cx * w, cy * h), False) >= 0
                    if not inside:
                        continue
                tier = mapper.auto_placement_tier(cx, cy)
                new_dots.append(
                    GoodsDot(
                        dot_id=f"auto_dot_{int(time.time())}_{idx}",
                        shelf_id=shelf.shelf_id if shelf else "shelf_a",
                        name=f"Shelf Item #{idx + 1}",
                        x_norm=float(np.clip(cx, 0.01, 0.99)),
                        y_norm=float(np.clip(cy, 0.01, 0.99)),
                        tags=ElementTags(
                            category="Detected SKU",
                            visual_cue="Auto-Detected",
                            placement_promo=tier,
                        ),
                    )
                )
        return (new_dots, f"Auto-placed {len(new_dots)} White Dots via f1_shelf_items.pt.")

    def run(self) -> None:
        self._running = True
        if self.source.startswith("synthetic://"):
            self._run_synthetic_loop()
        else:
            self._run_camera_loop()

    def _run_synthetic_loop(self) -> None:
        sim = SyntheticAisleSimulator(1280, 720)
        sim_t = 0.0
        fps_ema = 25.0
        while self._running:
            t0 = time.perf_counter()
            if not self._paused:
                sim_t += 0.04
                frame, raw_actors = sim.next_frame(sim_t, self.engine.config)
                with self._lock:
                    self._last_raw_frame = frame
                    self._last_raw_actors = raw_actors
                result = self.engine.process_frame(frame, raw_actors, sim_t)
                elapsed = max(time.perf_counter() - t0, 1e-3)
                fps_ema = 0.85 * fps_ema + 0.15 * min(60.0, 1.0 / elapsed)
                self.frame_ready.emit(frame, result, fps_ema, f"{self._device_str} (Sim Ready)")

            sleep_s = max(0.005, 0.04 - (time.perf_counter() - t0))
            time.sleep(sleep_s)

    def _reader_thread_fn(self, cap: cv2.VideoCapture, is_file: bool, native_fps: float) -> None:
        frame_interval = 1.0 / max(min(native_fps, 30.0), 10.0)
        while self._running:
            if self._paused:
                time.sleep(0.03)
                continue
            t_read = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue

            # Safeguard 1: Drop stale frame so queue never backs up RAM during crowd spikes
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._frame_queue.put_nowait((frame, time.perf_counter()))
            except queue.Full:
                pass

            if is_file:
                rem = frame_interval - (time.perf_counter() - t_read)
                if rem > 0.002:
                    time.sleep(rem)

    def _run_camera_loop(self) -> None:
        try:
            self._ensure_models_loaded()
        except Exception as exc:
            self.status_message.emit(f"YOLO load error: {exc}")
            return

        cap_arg: int | str = int(self.source) if self.source.isdigit() else self.source
        is_file = isinstance(cap_arg, str) and Path(cap_arg).exists()
        cap = cv2.VideoCapture(cap_arg)
        if not cap.isOpened():
            self.status_message.emit(f"Cannot open video source: {self.source}")
            return

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        reader = threading.Thread(
            target=self._reader_thread_fn, args=(cap, is_file, native_fps), daemon=True
        )
        reader.start()

        start_wall = time.perf_counter()
        fps_ema = 24.0

        try:
            while self._running:
                if self._paused:
                    time.sleep(0.03)
                    continue
                try:
                    frame, _ = self._frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                t0 = time.perf_counter()
                ts = t0 - start_wall
                params = self.engine.config.f1_params

                assert self._pose_model is not None
                results = self._pose_model.track(
                    frame,
                    persist=True,
                    tracker="botsort.yaml",
                    conf=params.pose_conf,
                    max_det=params.max_det,
                    quantize="fp16" if self._use_half else None,
                    device=0 if self._use_half else "cpu",
                    classes=[0],
                    verbose=False,
                )

                raw_actors = self._extract_pose_actors(results)
                with self._lock:
                    self._last_raw_frame = frame
                    self._last_raw_actors = raw_actors

                proc = self.engine.process_frame(frame, raw_actors, ts)
                dt_inf = max(time.perf_counter() - t0, 1e-3)
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt_inf)
                self.frame_ready.emit(frame, proc, fps_ema, self._device_str)
        finally:
            self._running = False
            reader.join(timeout=1.0)
            cap.release()

    @staticmethod
    def _extract_pose_actors(results) -> list[RawPoseActor]:
        actors: list[RawPoseActor] = []
        if not results:
            return actors
        res = results[0]
        if res.boxes is None or res.keypoints is None or res.boxes.id is None:
            return actors

        ids = res.boxes.id.detach().cpu().numpy().astype(int)
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        kps_xy = res.keypoints.xy.detach().cpu().numpy()
        kps_cf = (
            res.keypoints.conf.detach().cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones((len(ids), 17), dtype=np.float32)
        )

        for idx, tid in enumerate(ids):
            b = xyxy[idx]
            actors.append(
                RawPoseActor(
                    track_id=int(tid),
                    bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    conf=float(confs[idx]),
                    keypoints_xy=kps_xy[idx].astype(np.float32),
                    keypoints_conf=kps_cf[idx].astype(np.float32),
                )
            )
        return actors

