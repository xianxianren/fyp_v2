"""ArUco Fiducial Badge + Sticky Torso-HSV Uniform Staff Separation Filter."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.store_schema import StaffProfile


class StaffFilter:
    """Identifies store workers via ArUco markers and/or enrolled torso uniform color profiles."""

    def __init__(self, profile: StaffProfile) -> None:
        self.profile = profile
        dict_id = getattr(cv2.aruco, profile.aruco_dict_name, cv2.aruco.DICT_4X4_50)
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        # Sticky per-session memory: track_id -> reason string, plus auto-latched HSV histograms
        self.latched_staff_tracks: dict[int, str] = {}
        self.session_staff_hists: list[np.ndarray] = []

    def update_profile(self, profile: StaffProfile) -> None:
        self.profile = profile

    def reset_session(self) -> None:
        self.latched_staff_tracks.clear()
        self.session_staff_hists.clear()

    def detect_aruco_centers(self, frame_bgr: np.ndarray) -> list[tuple[int, float, float]]:
        """Detect ArUco markers in frame and return list of (marker_id, cx, cy)."""
        if not self.profile.aruco_enabled:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        found: list[tuple[int, float, float]] = []
        if ids is not None and len(corners) > 0:
            valid_set = set(self.profile.valid_aruco_ids)
            for marker_corners, marker_id_arr in zip(corners, ids):
                mid = int(marker_id_arr[0])
                if valid_set and mid not in valid_set:
                    continue
                pts = marker_corners[0]
                cx = float(np.mean(pts[:, 0]))
                cy = float(np.mean(pts[:, 1]))
                found.append((mid, cx, cy))
        return found

    @staticmethod
    def extract_torso_hist_and_hex(
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        keypoints_xy: np.ndarray | None = None,
        keypoints_conf: np.ndarray | None = None,
        kp_thresh: float = 0.20,
    ) -> tuple[np.ndarray | None, str]:
        """Extract L1-normalized 8x6 Hue-Saturation torso histogram and dominant hex swatch."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy

        # Prefer shoulder-to-hip torso crop when pose keypoints are confident
        if (
            keypoints_xy is not None
            and keypoints_conf is not None
            and len(keypoints_xy) >= 13
            and keypoints_conf[5] >= kp_thresh
            and keypoints_conf[6] >= kp_thresh
        ):
            sx1 = min(float(keypoints_xy[5, 0]), float(keypoints_xy[6, 0]))
            sx2 = max(float(keypoints_xy[5, 0]), float(keypoints_xy[6, 0]))
            sy = 0.5 * (float(keypoints_xy[5, 1]) + float(keypoints_xy[6, 1]))
            if keypoints_conf[11] >= kp_thresh and keypoints_conf[12] >= kp_thresh:
                hy = 0.5 * (float(keypoints_xy[11, 1]) + float(keypoints_xy[12, 1]))
            else:
                hy = sy + 0.35 * (y2 - y1)
            pad_x = max(0.15 * (sx2 - sx1), 8.0)
            cx1, cy1, cx2, cy2 = int(sx1 - pad_x), int(sy), int(sx2 + pad_x), int(hy)
        else:
            bw, bh = x2 - x1, y2 - y1
            cx1 = int(x1 + 0.22 * bw)
            cx2 = int(x2 - 0.22 * bw)
            cy1 = int(y1 + 0.22 * bh)
            cy2 = int(y1 + 0.58 * bh)

        cx1, cx2 = max(0, cx1), min(w_img, cx2)
        cy1, cy2 = max(0, cy1), min(h_img, cy2)
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            return (None, "#64748B")

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 6], [0, 180, 0, 256])
        total = float(np.sum(hist))
        if total <= 1e-6:
            return (None, "#64748B")
        hist_norm = (hist / total).flatten().astype(np.float32)

        mean_bgr = np.mean(crop.reshape(-1, 3), axis=0)
        b, g, r = int(mean_bgr[0]), int(mean_bgr[1]), int(mean_bgr[2])
        hex_color = f"#{r:02X}{g:02X}{b:02X}"
        return (hist_norm, hex_color)

    @staticmethod
    def hist_similarity(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
        if h1 is None or h2 is None or h1.shape != h2.shape:
            return 0.0
        dist = float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
        return float(np.clip(1.0 - dist, 0.0, 1.0))

    @staticmethod
    def assign_aruco_to_actors(
        aruco_markers: list[tuple[int, float, float]],
        actor_boxes: list[tuple[int, tuple[float, float, float, float]]],
    ) -> dict[int, int]:
        """Assign each detected ArUco badge exclusively to the closest matching actor torso."""
        assigned: dict[int, int] = {}
        for mid, mx, my in aruco_markers:
            best_tid: int | None = None
            best_dist = float("inf")
            for tid, (x1, y1, x2, y2) in actor_boxes:
                bw, bh = x2 - x1, y2 - y1
                # Badge must lie inside upper-body region (head/chest/waist), not down by feet
                if not ((x1 - 0.05 * bw) <= mx <= (x2 + 0.05 * bw) and y1 <= my <= (y1 + 0.70 * bh)):
                    continue
                torso_cx = 0.5 * (x1 + x2)
                torso_cy = y1 + 0.36 * bh
                d = (mx - torso_cx) ** 2 + (my - torso_cy) ** 2
                if d < best_dist:
                    best_dist = d
                    best_tid = tid
            if best_tid is not None:
                assigned[best_tid] = mid
        return assigned

    def classify_actor(
        self,
        track_id: int,
        torso_hist: np.ndarray | None,
        matched_aruco_id: int | None,
    ) -> tuple[bool, str]:
        """Return (is_staff, badge_reason). Latches track_id once ArUco is read even once."""
        if track_id in self.latched_staff_tracks:
            return (True, self.latched_staff_tracks[track_id])

        if matched_aruco_id is not None:
            reason = f"ArUco #{matched_aruco_id}"
            self.latched_staff_tracks[track_id] = reason
            if torso_hist is not None and len(self.session_staff_hists) < 12:
                self.session_staff_hists.append(torso_hist)
            return (True, reason)

        if torso_hist is not None:
            thresh = self.profile.similarity_threshold
            for enrolled in self.profile.uniform_hsv_histograms:
                arr = np.array(enrolled, dtype=np.float32)
                if self.hist_similarity(torso_hist, arr) >= thresh:
                    self.latched_staff_tracks[track_id] = "Uniform"
                    return (True, "Uniform")
            for auto_h in self.session_staff_hists:
                if self.hist_similarity(torso_hist, auto_h) >= max(thresh, 0.68):
                    self.latched_staff_tracks[track_id] = "Sticky-Uniform"
                    return (True, "Sticky-Uniform")

        return (False, "Customer")
