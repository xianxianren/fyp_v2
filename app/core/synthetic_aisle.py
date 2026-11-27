"""Built-in Synthetic Convenience-Store Aisle Generator with Real ArUco Badge & 17-KP Actors.

Feeds real BGR frames + COCO-17 pose actors through the exact same `ShelfAnalyticsEngine`
so the entire Function 1 pipeline (ArUco detection, 3-Tier Gaze, White-Dot Loading Rings,
Virtual-Palm Pick-Up / Put-Back, and AES Leaderboard) works live out of the box.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.core.f1_engine import RawPoseActor
from app.core.store_schema import StoreConfig


class SyntheticAisleSimulator:
    """Generates clean 1280x720 convenience-store shelf frames and animated shoppers/staff."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self._aruco_badge = cv2.aruco.generateImageMarker(aruco_dict, 7, 36)
        self._aruco_badge_bgr = cv2.cvtColor(self._aruco_badge, cv2.COLOR_GRAY2BGR)

    def next_frame(self, t_sec: float, config: StoreConfig) -> tuple[np.ndarray, list[RawPoseActor]]:
        w, h = self.width, self.height
        frame = np.full((h, w, 3), (22, 25, 32), dtype=np.uint8)

        # Floor tiles & aisle perspective lines
        floor_y = int(0.69 * h)
        cv2.rectangle(frame, (0, floor_y), (w, h), (28, 32, 41), -1)
        cv2.line(frame, (0, floor_y), (w, floor_y), (48, 54, 68), 2)
        for gx in range(80, w, 160):
            cv2.line(frame, (gx, floor_y), (int((gx - w / 2) * 1.35 + w / 2), h), (35, 40, 50), 1)

        # Gondola Shelf Unit backdrop matching default [0.14, 0.12] -> [0.83, 0.68]
        sx1, sy1, sx2, sy2 = int(0.13 * w), int(0.12 * h), int(0.83 * w), int(0.69 * h)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (34, 39, 49), -1)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (58, 65, 80), 2)

        # 3 Horizontal shelf planks + yellow promo rail strips
        for tier_y in (0.34, 0.51, 0.66):
            py = int(tier_y * h)
            cv2.rectangle(frame, (sx1, py), (sx2, py + 8), (68, 76, 92), -1)

        # Render crisp flat product boxes behind each configured GoodsDot
        palette_bgr = {
            "Bright Red Pack": (52, 56, 210),
            "Signature Green": (75, 155, 40),
            "High-Contrast Blue": (205, 110, 35),
            "High-Contrast Yellow": (35, 185, 235),
            "Minimalist Clear": (175, 182, 190),
        }
        for dot in config.goods_dots:
            dx, dy = int(dot.x_norm * w), int(dot.y_norm * h)
            col = palette_bgr.get(dot.tags.visual_cue, (130, 140, 155))
            bw, bh = 38, 46
            cv2.rectangle(frame, (dx - bw, dy - bh), (dx + bw, dy + bh // 2), col, -1)
            cv2.rectangle(frame, (dx - bw, dy - bh), (dx + bw, dy + bh // 2), (25, 28, 35), 1)
            if "Promo" in dot.tags.placement_promo:
                cv2.rectangle(frame, (dx - 22, dy + bh // 2 + 2), (dx + 22, dy + bh // 2 + 10), (20, 190, 245), -1)

        actors: list[RawPoseActor] = []
        cycle = t_sec % 24.0

        # Actor #101: Engaged Buyer — walks in, stops facing shelf (back to camera), fills ring, grabs item!
        actors.append(self._build_engaged_buyer(frame, cycle, config))

        # Actor #102: Hesitant Browser — browses side-profile, picks up item, then puts it back!
        actors.append(self._build_putback_shopper(frame, (t_sec + 1.5) % 20.0, config))

        # Actor #103: Brisk Passerby — walks across aisle without stopping
        pass_phase = (t_sec % 11.0) / 11.0
        px = int((0.92 - 0.84 * pass_phase) * w)
        py_foot = int(0.91 * h)
        actors.append(
            self._make_person(
                frame=frame,
                track_id=103 + int(t_sec // 11.0) * 10,
                foot_xy=(px, py_foot),
                facing="LEFT",
                shirt_bgr=(140, 95, 70),
                reach_target=None,
                draw_aruco=False,
            )
        )

        # Actor #901: Store Staff wearing real 4x4 ArUco Marker #7 (auto-latched & excluded!)
        staff_x = int((0.76 + 0.05 * math.sin(t_sec * 0.6)) * w)
        staff_face = "FRONT_CAMERA" if (int(t_sec) % 8) < 3 else "INTO_SHELF"
        actors.append(
            self._make_person(
                frame=frame,
                track_id=901,
                foot_xy=(staff_x, int(0.79 * h)),
                facing=staff_face,
                shirt_bgr=(55, 135, 30),
                reach_target=None,
                draw_aruco=(staff_face == "FRONT_CAMERA"),
            )
        )

        return (frame, actors)

    def _build_engaged_buyer(
        self, frame: np.ndarray, cycle: float, config: StoreConfig
    ) -> RawPoseActor:
        w, h = self.width, self.height
        target_dot = config.goods_dots[1] if len(config.goods_dots) > 1 else None
        tx = int(target_dot.x_norm * w) if target_dot else int(0.36 * w)
        ty = int(target_dot.y_norm * h) if target_dot else int(0.28 * h)

        if cycle < 3.0:
            x = int(0.10 * w + (tx - 0.10 * w) * (cycle / 3.0))
            facing = "RIGHT"
            reach = None
        elif cycle < 10.5:
            x = tx + int(6 * math.sin(cycle * 0.9))
            facing = "INTO_SHELF"
            # Extend right hand into target White Dot between 8.2s and 9.6s -> triggers PICK-UP!
            reach = (tx, ty) if (8.2 <= cycle <= 9.6) else None
        else:
            prog = min(1.0, (cycle - 10.5) / 5.0)
            x = int(tx + (0.90 * w - tx) * prog)
            facing = "RIGHT"
            reach = None

        return self._make_person(
            frame=frame,
            track_id=101,
            foot_xy=(x, int(0.77 * h)),
            facing=facing,
            shirt_bgr=(175, 125, 45),
            reach_target=reach,
            draw_aruco=False,
        )

    def _build_putback_shopper(
        self, frame: np.ndarray, cycle: float, config: StoreConfig
    ) -> RawPoseActor:
        w, h = self.width, self.height
        idx = min(5, len(config.goods_dots) - 1)
        target_dot = config.goods_dots[idx] if idx >= 0 else None
        tx = int(target_dot.x_norm * w) if target_dot else int(0.55 * w)
        ty = int(target_dot.y_norm * h) if target_dot else int(0.45 * h)

        if cycle < 2.5:
            x = int(0.88 * w - (0.88 * w - (tx + 55)) * (cycle / 2.5))
            facing = "LEFT"
            reach = None
        elif cycle < 14.0:
            x = tx + 48
            facing = "LEFT"
            # First reach at 5.5-6.6s (PICK-UP), retract to inspect, then second reach at 9.2-10.4s (PUT-BACK!)
            if (5.5 <= cycle <= 6.6) or (9.2 <= cycle <= 10.4):
                reach = (tx, ty)
            else:
                reach = None
        else:
            prog = min(1.0, (cycle - 14.0) / 5.0)
            x = int((tx + 48) * (1.0 - prog) + 0.08 * w * prog)
            facing = "LEFT"
            reach = None

        return self._make_person(
            frame=frame,
            track_id=102,
            foot_xy=(x, int(0.78 * h)),
            facing=facing,
            shirt_bgr=(95, 85, 165),
            reach_target=reach,
            draw_aruco=False,
        )

    def _make_person(
        self,
        frame: np.ndarray,
        track_id: int,
        foot_xy: tuple[int, int],
        facing: str,
        shirt_bgr: tuple[int, int, int],
        reach_target: tuple[int, int] | None,
        draw_aruco: bool,
    ) -> RawPoseActor:
        fx, fy = foot_xy
        body_h = 345
        top_y = fy - body_h
        sh_y = top_y + 68
        hip_y = top_y + 195
        head_y = top_y + 28

        # Draw clean flat silhouette on frame so torso HSV & ArUco work on real pixels
        cv2.rectangle(frame, (fx - 26, sh_y), (fx + 26, hip_y), shirt_bgr, -1)
        cv2.rectangle(frame, (fx - 20, hip_y), (fx + 20, fy - 8), (45, 50, 62), -1)
        cv2.circle(frame, (fx, head_y), 18, (175, 155, 140), -1)

        if draw_aruco:
            bh, bw = self._aruco_badge_bgr.shape[:2]
            bx1, by1 = fx - bw // 2, sh_y + 14
            bx2, by2 = bx1 + bw, by1 + bh
            if 0 <= bx1 and bx2 <= self.width and 0 <= by1 and by2 <= self.height:
                cv2.rectangle(frame, (bx1 - 4, by1 - 4), (bx2 + 4, by2 + 4), (255, 255, 255), -1)
                frame[by1:by2, bx1:bx2] = self._aruco_badge_bgr

        kp_xy = np.zeros((17, 2), dtype=np.float32)
        kp_cf = np.full((17,), 0.88, dtype=np.float32)

        if facing == "INTO_SHELF":
            # Back to camera -> left_shoulder(5).x < right_shoulder(6).x; face keypoints occluded!
            kp_cf[0:3] = 0.05
            kp_xy[3] = [fx - 14, head_y]
            kp_xy[4] = [fx + 14, head_y]
            kp_xy[5] = [fx - 26, sh_y]
            kp_xy[6] = [fx + 26, sh_y]
        elif facing == "FRONT_CAMERA":
            # Facing camera -> left_shoulder(5).x > right_shoulder(6).x + visible symmetric eyes/nose
            kp_xy[0] = [fx, head_y + 2]
            kp_xy[1] = [fx + 7, head_y - 3]
            kp_xy[2] = [fx - 7, head_y - 3]
            kp_xy[3] = [fx + 15, head_y]
            kp_xy[4] = [fx - 15, head_y]
            kp_xy[5] = [fx + 26, sh_y]
            kp_xy[6] = [fx - 26, sh_y]
        elif facing == "LEFT":
            kp_xy[0] = [fx - 18, head_y]
            kp_xy[1] = [fx - 13, head_y - 4]
            kp_cf[2] = 0.08
            kp_xy[3] = [fx + 2, head_y]
            kp_cf[4] = 0.08
            kp_xy[5] = [fx - 6, sh_y]
            kp_xy[6] = [fx + 8, sh_y]
        else:  # RIGHT
            kp_xy[0] = [fx + 18, head_y]
            kp_cf[1] = 0.08
            kp_xy[2] = [fx + 13, head_y - 4]
            kp_cf[3] = 0.08
            kp_xy[4] = [fx - 2, head_y]
            kp_xy[5] = [fx - 8, sh_y]
            kp_xy[6] = [fx + 6, sh_y]

        # Arms / Elbows / Wrists
        kp_xy[7] = [fx - 30, sh_y + 42]
        kp_xy[9] = [fx - 28, sh_y + 82]
        if reach_target is not None:
            tx, ty = reach_target
            sh_r = kp_xy[6]
            vec = np.array([tx - sh_r[0], ty - sh_r[1]], dtype=np.float32)
            # Position elbow & wrist so Virtual Palm (W + 0.38*(W-E)) lands right on target!
            elbow = sh_r + 0.42 * vec
            wrist = sh_r + 0.84 * vec
            kp_xy[8] = elbow
            kp_xy[10] = wrist
            cv2.line(frame, (int(sh_r[0]), int(sh_r[1])), (int(elbow[0]), int(elbow[1])), shirt_bgr, 7)
            cv2.line(frame, (int(elbow[0]), int(elbow[1])), (int(wrist[0]), int(wrist[1])), (185, 165, 150), 6)
        else:
            kp_xy[8] = [fx + 30, sh_y + 42]
            kp_xy[10] = [fx + 28, sh_y + 82]

        # Hips, Knees, Ankles
        kp_xy[11] = [fx - 16, hip_y]
        kp_xy[12] = [fx + 16, hip_y]
        kp_xy[13] = [fx - 16, hip_y + 52]
        kp_xy[14] = [fx + 16, hip_y + 52]
        kp_xy[15] = [fx - 15, fy - 4]
        kp_xy[16] = [fx + 15, fy - 4]

        bbox = (float(fx - 38), float(top_y), float(fx + 38), float(fy))
        return RawPoseActor(
            track_id=track_id,
            bbox_xyxy=bbox,
            conf=0.92,
            keypoints_xy=kp_xy,
            keypoints_conf=kp_cf,
        )
