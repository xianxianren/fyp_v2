"""Planar Shelf Homography, 2-Band Foot Depth Gate, and Vectorized Vision Coverage Math."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from app.core.store_schema import ShelfUnit


DepthBand = Literal["REACH", "BROWSE", "FAR"]


class ShelfPlaneMapper:
    """Maps tilted camera pixels <-> metric shelf-plane coordinates (cm) & floor depth strips."""

    def __init__(self, shelf: ShelfUnit | None, frame_w: int, frame_h: int) -> None:
        self.shelf = shelf
        self.frame_w = max(frame_w, 1)
        self.frame_h = max(frame_h, 1)
        self.h_img_to_cm: np.ndarray | None = None
        self.h_cm_to_img: np.ndarray | None = None
        self.quad_px: np.ndarray | None = None
        self.reach_poly_px: np.ndarray | None = None
        self.browse_poly_px: np.ndarray | None = None

        if shelf is not None and len(shelf.f1_quad_norm) == 4:
            pts_img = np.array(
                [[pt[0] * self.frame_w, pt[1] * self.frame_h] for pt in shelf.f1_quad_norm],
                dtype=np.float32,
            )
            pts_cm = np.array(
                [
                    [0.0, 0.0],
                    [shelf.width_cm, 0.0],
                    [shelf.width_cm, shelf.height_cm],
                    [0.0, shelf.height_cm],
                ],
                dtype=np.float32,
            )
            self.quad_px = pts_img
            self.h_img_to_cm, _ = cv2.findHomography(pts_img, pts_cm)
            self.h_cm_to_img, _ = cv2.findHomography(pts_cm, pts_img)
            self._build_floor_bands(shelf, pts_img)

    def _build_floor_bands(self, shelf: ShelfUnit, quad_px: np.ndarray) -> None:
        # quad_px order: [TL, TR, BR, BL]
        tl, tr, br, bl = quad_px[0], quad_px[1], quad_px[2], quad_px[3]
        shelf_h_left = max(float(np.linalg.norm(bl - tl)), 40.0)
        shelf_h_right = max(float(np.linalg.norm(br - tr)), 40.0)

        if len(shelf.f1_reach_band_norm) >= 3:
            self.reach_poly_px = np.array(
                [[p[0] * self.frame_w, p[1] * self.frame_h] for p in shelf.f1_reach_band_norm],
                dtype=np.float32,
            )
        else:
            # Project floor reach strip (~0.7m out from shelf base) downward & slightly outward
            reach_l = np.array(
                [bl[0] - 0.04 * self.frame_w, min(self.frame_h - 2.0, bl[1] + 0.28 * shelf_h_left)],
                dtype=np.float32,
            )
            reach_r = np.array(
                [br[0] + 0.04 * self.frame_w, min(self.frame_h - 2.0, br[1] + 0.28 * shelf_h_right)],
                dtype=np.float32,
            )
            # Include small upward tolerance above base line for ankle keypoint variance
            top_l = np.array([bl[0] - 0.02 * self.frame_w, bl[1] - 0.06 * shelf_h_left], dtype=np.float32)
            top_r = np.array([br[0] + 0.02 * self.frame_w, br[1] - 0.06 * shelf_h_right], dtype=np.float32)
            self.reach_poly_px = np.array([top_l, top_r, reach_r, reach_l], dtype=np.float32)

        # Browse band extends from reach outer edge to ~1.5m across the aisle
        r_bl, r_br = self.reach_poly_px[3], self.reach_poly_px[2]
        browse_l = np.array(
            [r_bl[0] - 0.05 * self.frame_w, min(self.frame_h - 1.0, r_bl[1] + 0.34 * shelf_h_left)],
            dtype=np.float32,
        )
        browse_r = np.array(
            [r_br[0] + 0.05 * self.frame_w, min(self.frame_h - 1.0, r_br[1] + 0.34 * shelf_h_right)],
            dtype=np.float32,
        )
        self.browse_poly_px = np.array([r_bl, r_br, browse_r, browse_l], dtype=np.float32)

    def img_to_shelf_cm(self, x_px: float, y_px: float) -> tuple[float, float] | None:
        if self.h_img_to_cm is None:
            return None
        pt = np.array([[[x_px, y_px]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.h_img_to_cm)[0, 0]
        return (float(mapped[0]), float(mapped[1]))

    def auto_placement_tier(self, x_norm: float, y_norm: float) -> str:
        """Auto-derive vertical shelf tier from homography height above floor (or y_norm fallback)."""
        if self.shelf is not None and self.h_img_to_cm is not None:
            cm = self.img_to_shelf_cm(x_norm * self.frame_w, y_norm * self.frame_h)
            if cm is not None:
                _, v_from_top_cm = cm
                height_above_floor_cm = self.shelf.height_cm - v_from_top_cm
                if height_above_floor_cm >= 150.0:
                    return "Top-Reach"
                if height_above_floor_cm >= 105.0:
                    return "Eye-Level"
                if height_above_floor_cm >= 60.0:
                    return "Waist-Level"
                return "Bottom-Shelf"

        if y_norm < 0.22:
            return "Top-Reach"
        if y_norm < 0.38:
            return "Eye-Level"
        if y_norm < 0.54:
            return "Waist-Level"
        return "Bottom-Shelf"

    def local_px_per_cm(self, x_px: float, y_px: float) -> float:
        """Estimate local perspective pixel scale (px/cm) near (x_px, y_px) on the shelf plane."""
        if self.h_img_to_cm is None or self.h_cm_to_img is None:
            return max(self.frame_h / 260.0, 1.5)
        cm = self.img_to_shelf_cm(x_px, y_px)
        if cm is None:
            return max(self.frame_h / 260.0, 1.5)
        u, v = cm
        seg_cm = np.array([[[u, v], [u + 10.0, v], [u, v + 10.0]]], dtype=np.float32)
        seg_px = cv2.perspectiveTransform(seg_cm, self.h_cm_to_img)[0]
        dx = float(np.linalg.norm(seg_px[1] - seg_px[0])) / 10.0
        dy = float(np.linalg.norm(seg_px[2] - seg_px[0])) / 10.0
        scale = 0.5 * (dx + dy)
        return float(np.clip(scale, 1.2, 12.0))

    def classify_foot_depth(self, foot_x: float, foot_y: float) -> DepthBand:
        """Classify shopper floor position into REACH (0-0.7m), BROWSE (0.7-1.5m), or FAR."""
        if self.reach_poly_px is None or self.browse_poly_px is None:
            # Fallback if no 4-corner quad calibrated yet: allow reach across middle-lower aisle
            y_norm = foot_y / self.frame_h
            if y_norm <= 0.86:
                return "REACH"
            if y_norm <= 0.96:
                return "BROWSE"
            return "FAR"

        pt = (float(foot_x), float(foot_y))
        if cv2.pointPolygonTest(self.reach_poly_px, pt, False) >= 0:
            return "REACH"
        if cv2.pointPolygonTest(self.browse_poly_px, pt, False) >= 0:
            return "BROWSE"
        # Also treat standing slightly higher than base inside horizontal span as REACH
        x_min = float(np.min(self.reach_poly_px[:, 0]))
        x_max = float(np.max(self.reach_poly_px[:, 0]))
        y_top = float(np.min(self.quad_px[:, 1])) if self.quad_px is not None else 0.0
        y_reach_top = float(np.min(self.reach_poly_px[:, 1]))
        if x_min <= foot_x <= x_max and y_top <= foot_y <= y_reach_top:
            return "REACH"
        return "FAR"


def compute_cone_dot_weights(
    origin_xy: tuple[float, float],
    heading_rad: float,
    half_angle_rad: float,
    reach_px: float,
    dots_xy: np.ndarray,
) -> np.ndarray:
    """Vectorized 2D Gaze Sector coverage weights in [0.0, 1.0] (foveal center=1.0, edge=0.5)."""
    if len(dots_xy) == 0:
        return np.zeros((0,), dtype=np.float32)

    vecs = dots_xy - np.array(origin_xy, dtype=np.float32)
    dists = np.linalg.norm(vecs, axis=1)
    valid_dist = (dists >= 4.0) & (dists <= max(reach_px, 10.0))

    dir_vec = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
    safe_dists = np.where(dists > 1e-4, dists, 1.0)
    cos_angles = (vecs @ dir_vec) / safe_dists
    cos_thresh = math.cos(max(half_angle_rad, 0.05))

    in_cone = valid_dist & (cos_angles >= cos_thresh)
    # Centerline gets 1.0x fill rate, peripheral cone edge gets 0.5x fill rate
    norm_ang = np.clip((cos_angles - cos_thresh) / max(1.0 - cos_thresh, 1e-4), 0.0, 1.0)
    weights = np.where(in_cone, 0.5 + 0.5 * norm_ang, 0.0)
    return weights.astype(np.float32)


def compute_spotlight_dot_weights(
    center_xy: tuple[float, float],
    rx_px: float,
    ry_px: float,
    dots_xy: np.ndarray,
) -> np.ndarray:
    """Vectorized 2D Elliptical Shelf Spotlight weights when shopper faces directly into shelf."""
    if len(dots_xy) == 0:
        return np.zeros((0,), dtype=np.float32)

    dx = (dots_xy[:, 0] - center_xy[0]) / max(rx_px, 8.0)
    dy = (dots_xy[:, 1] - center_xy[1]) / max(ry_px, 8.0)
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    weights = np.where(inside, 1.0 - 0.45 * np.sqrt(np.clip(r2, 0.0, 1.0)), 0.0)
    return weights.astype(np.float32)

