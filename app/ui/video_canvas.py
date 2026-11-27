"""Interactive Flat Video Canvas for Function 1 (White-Dot Rings, Focus Cone/Spotlight & Calibration)."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from app.core.f1_engine import ActorRenderState, DotVisualState, FrameProcessResult
from app.core.geometry import build_3d_beam_polygon_px
from app.ui import theme


CanvasToolMode = Literal["inspect", "add_dot", "calibrate_shelf", "enroll_staff"]


class F1VideoCanvas(QtWidgets.QWidget):
    """High-DPI crisp flat QPainter overlay canvas supporting Click-to-Inspect and Shelf Authoring."""

    actor_clicked = QtCore.Signal(object)          # int | None (track_id or None to clear focus)
    dot_add_requested = QtCore.Signal(float, float)  # (x_norm, y_norm)
    dot_edit_requested = QtCore.Signal(str)          # dot_id
    shelf_quad_completed = QtCore.Signal(object)     # list[[x_norm, y_norm] x 4]
    staff_enroll_clicked = QtCore.Signal(int)        # track_id

    # COCO upper-body skeleton pairs for clean Focus Mode inspection
    _POSE_EDGES = [
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)
    ]

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 320)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self.tool_mode: CanvasToolMode = "inspect"
        self.overlay_mode: Literal["focus", "shelf_heat", "all_cones", "calibration"] = "focus"
        self.focused_track_id: int | None = None

        self._qimage: QtGui.QImage | None = None
        self._frame_w: int = 1280
        self._frame_h: int = 720
        self._result: FrameProcessResult | None = None
        self._pending_pts_norm: list[list[float]] = []
        self._hover_norm: tuple[float, float] | None = None

    def set_tool_mode(self, mode: CanvasToolMode) -> None:
        self.tool_mode = mode
        self._pending_pts_norm.clear()
        cursors = {
            "inspect": QtCore.Qt.CursorShape.PointingHandCursor,
            "add_dot": QtCore.Qt.CursorShape.CrossCursor,
            "calibrate_shelf": QtCore.Qt.CursorShape.CrossCursor,
            "enroll_staff": QtCore.Qt.CursorShape.PointingHandCursor,
        }
        self.setCursor(cursors.get(mode, QtCore.Qt.CursorShape.ArrowCursor))
        self.update()

    def cycle_overlay_mode(self) -> str:
        order: list[Literal["focus", "shelf_heat", "all_cones", "calibration"]] = [
            "focus",
            "shelf_heat",
            "all_cones",
            "calibration",
        ]
        nxt = order[(order.index(self.overlay_mode) + 1) % len(order)]
        self.overlay_mode = nxt
        self.update()
        labels = {
            "focus": "Overlays: Clean Focus",
            "shelf_heat": "Overlays: Shelf Attention Heat",
            "all_cones": "Overlays: All Cones",
            "calibration": "Overlays: Shelf Geometry",
        }
        return labels[nxt]

    def update_frame(self, frame_bgr: np.ndarray, result: FrameProcessResult, focused_id: int | None) -> None:
        h, w = frame_bgr.shape[:2]
        self._frame_w, self._frame_h = w, h
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Keep owned copy inside QImage so worker buffer reuse is safe
        self._qimage = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()
        self._result = result
        self.focused_track_id = focused_id
        self.update()

    def _video_rect(self) -> QtCore.QRectF:
        cw, ch = float(self.width()), float(self.height())
        if cw <= 2 or ch <= 2:
            return QtCore.QRectF(0, 0, 1, 1)
        scale = min(cw / self._frame_w, ch / self._frame_h)
        vw, vh = self._frame_w * scale, self._frame_h * scale
        return QtCore.QRectF(0.5 * (cw - vw), 0.5 * (ch - vh), vw, vh)

    def _px_to_canvas(self, x_px: float, y_px: float, vrect: QtCore.QRectF) -> QtCore.QPointF:
        return QtCore.QPointF(
            vrect.left() + (x_px / self._frame_w) * vrect.width(),
            vrect.top() + (y_px / self._frame_h) * vrect.height(),
        )

    def _canvas_to_norm(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        vrect = self._video_rect()
        if not vrect.contains(pos):
            return None
        xn = (pos.x() - vrect.left()) / max(vrect.width(), 1.0)
        yn = (pos.y() - vrect.top()) / max(vrect.height(), 1.0)
        return (float(np.clip(xn, 0.0, 1.0)), float(np.clip(yn, 0.0, 1.0)))

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        self._hover_norm = self._canvas_to_norm(event.position())
        if self._pending_pts_norm:
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        norm = self._canvas_to_norm(event.position())
        if norm is None:
            return
        xn, yn = norm
        x_px, y_px = xn * self._frame_w, yn * self._frame_h

        # Right-click edits an existing White Dot
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            hit_dot = self._find_dot_near(x_px, y_px)
            if hit_dot is not None:
                self.dot_edit_requested.emit(hit_dot.dot_id)
                return

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        if self.tool_mode == "add_dot":
            self.dot_add_requested.emit(xn, yn)
            return

        if self.tool_mode == "calibrate_shelf":
            self._pending_pts_norm.append([xn, yn])
            if len(self._pending_pts_norm) == 4:
                quad = list(self._pending_pts_norm)
                self._pending_pts_norm.clear()
                self.shelf_quad_completed.emit(quad)
            self.update()
            return

        if self.tool_mode == "enroll_staff":
            hit_actor = self._find_actor_at(x_px, y_px)
            if hit_actor is not None:
                self.staff_enroll_clicked.emit(hit_actor.track_id)
            return

        # Default: Inspect (Focus Mode)
        hit_actor = self._find_actor_at(x_px, y_px)
        if hit_actor is not None:
            new_focus = None if self.focused_track_id == hit_actor.track_id else hit_actor.track_id
            self.actor_clicked.emit(new_focus)
        else:
            self.actor_clicked.emit(None)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        norm = self._canvas_to_norm(event.position())
        if norm is not None:
            hit_dot = self._find_dot_near(norm[0] * self._frame_w, norm[1] * self._frame_h)
            if hit_dot is not None:
                self.dot_edit_requested.emit(hit_dot.dot_id)

    def _find_actor_at(self, x_px: float, y_px: float) -> ActorRenderState | None:
        if self._result is None:
            return None
        for actor in reversed(self._result.actors):
            x1, y1, x2, y2 = actor.bbox_xyxy
            if x1 <= x_px <= x2 and y1 <= y_px <= y2:
                return actor
        return None

    def _find_dot_near(self, x_px: float, y_px: float, tol_px: float = 22.0) -> DotVisualState | None:
        if self._result is None:
            return None
        for dot in self._result.dots:
            if math.hypot(dot.x_px - x_px, dot.y_px - y_px) <= tol_px:
                return dot
        return None

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(theme.BG_BASE))

        vrect = self._video_rect()
        if self._qimage is not None:
            painter.drawImage(vrect, self._qimage)
        else:
            painter.setPen(QtGui.QColor(theme.TEXT_MUTED))
            painter.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, "Initializing Video Stream...")
            return

        # Hairline frame border around active feed
        painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(vrect)

        if self._result is None:
            return

        res = self._result
        scale = vrect.width() / max(self._frame_w, 1)

        # 1. Optional Calibration Geometry or Cumulative Shelf Attention Heatmap
        if self.overlay_mode == "calibration" or self.tool_mode == "calibrate_shelf":
            self._draw_calibration_layers(painter, res, vrect)
        elif self.overlay_mode == "shelf_heat":
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            self._draw_shelf_attention_heatmap(painter, res, vrect, scale)

        # 2. Merchandise White Dots + Flat Circular Loading Rings
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        for dot in res.dots:
            self._draw_white_dot_ring(painter, dot, vrect, scale)

        # 3. Actors: Clean #ID crowd boxes vs Focus/Spy Mode full Vision Cone + Pose + Virtual Palm
        for actor in res.actors:
            is_focused = (self.focused_track_id == actor.track_id)
            show_rich = (
                not actor.is_staff
                and (
                    is_focused
                    or self.overlay_mode == "all_cones"
                    or (self.focused_track_id is None and actor.action_state in ("LOOKING", "PICK-UP", "PUT-BACK"))
                )
            )
            if show_rich:
                self._draw_actor_vision_and_pose(painter, actor, vrect, scale, is_focused)
            self._draw_actor_box(painter, actor, vrect, is_focused)

        # 4. In-progress interactive calibration polygon / banner hint
        self._draw_active_tool_feedback(painter, vrect)

    def _draw_calibration_layers(
        self, painter: QtGui.QPainter, res: FrameProcessResult, vrect: QtCore.QRectF
    ) -> None:
        if res.browse_poly_px is not None:
            poly = QtGui.QPolygonF([self._px_to_canvas(p[0], p[1], vrect) for p in res.browse_poly_px])
            painter.setPen(QtGui.QPen(QtGui.QColor(6, 182, 212, 110), 1, QtCore.Qt.PenStyle.DashLine))
            painter.setBrush(QtGui.QColor(6, 182, 212, 20))
            painter.drawPolygon(poly)

        if res.reach_poly_px is not None:
            poly = QtGui.QPolygonF([self._px_to_canvas(p[0], p[1], vrect) for p in res.reach_poly_px])
            painter.setPen(QtGui.QPen(QtGui.QColor(16, 185, 129, 150), 1))
            painter.setBrush(QtGui.QColor(16, 185, 129, 28))
            painter.drawPolygon(poly)

        if res.shelf_quad_px is not None:
            poly = QtGui.QPolygonF([self._px_to_canvas(p[0], p[1], vrect) for p in res.shelf_quad_px])
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_CYAN), 1))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawPolygon(poly)

    def _draw_shelf_attention_heatmap(
        self,
        painter: QtGui.QPainter,
        res: FrameProcessResult,
        vrect: QtCore.QRectF,
        scale: float,
    ) -> None:
        """Render Cactus-AI-style cumulative visual attention heatmap over the shelf plane & product slots."""
        if res.shelf_quad_px is not None:
            poly = QtGui.QPolygonF([self._px_to_canvas(p[0], p[1], vrect) for p in res.shelf_quad_px])
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
            painter.setBrush(QtGui.QColor(15, 17, 21, 95))
            painter.drawPolygon(poly)

        font = QtGui.QFont("Consolas", 8)
        font.setBold(True)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)

        for dot in res.dots:
            pt = self._px_to_canvas(dot.x_px, dot.y_px, vrect)
            h_val = dot.heat_norm

            if dot.total_dwell_s < 0.5 and dot.lookers_count == 0:
                rgb = (100, 116, 139)   # Ignored / Cold Slate
                outer_a, inner_a = 45, 85
                lbl = f"{dot.total_dwell_s:.1f}s COLD"
            elif h_val < 0.35:
                rgb = (6, 182, 212)     # Low Notice Cyan
                outer_a, inner_a = 55, 110
                lbl = f"{dot.total_dwell_s:.1f}s • {dot.lookers_count}L"
            elif h_val < 0.65:
                rgb = (16, 185, 129)    # Moderate Dwell Emerald
                outer_a, inner_a = 65, 128
                lbl = f"{dot.total_dwell_s:.1f}s • {dot.lookers_count}L"
            elif h_val < 0.85:
                rgb = (245, 158, 11)    # Warm Attention Amber
                outer_a, inner_a = 78, 145
                lbl = f"{dot.total_dwell_s:.1f}s • {dot.lookers_count}L"
            else:
                rgb = (239, 68, 68)     # Hot Zone Coral Red
                outer_a, inner_a = 90, 165
                lbl = f"{dot.total_dwell_s:.1f}s • {dot.lookers_count}L"

            outer_r = max(22.0, (28.0 + 18.0 * h_val) * scale)
            inner_r = 0.56 * outer_r

            painter.setPen(QtGui.QPen(QtGui.QColor(rgb[0], rgb[1], rgb[2], 170), 1))
            painter.setBrush(QtGui.QColor(rgb[0], rgb[1], rgb[2], outer_a))
            painter.drawEllipse(pt, outer_r, outer_r)

            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(rgb[0], rgb[1], rgb[2], inner_a))
            painter.drawEllipse(pt, inner_r, inner_r)

            # Flat telemetry pill below each product slot
            tw = fm.horizontalAdvance(lbl) + 8
            th = 14
            pill = QtCore.QRectF(pt.x() - 0.5 * tw, pt.y() + max(13.0, 14.0 * scale), tw, th)
            painter.fillRect(pill, QtGui.QColor("#161920"))
            painter.setPen(QtGui.QPen(QtGui.QColor(rgb[0], rgb[1], rgb[2], 190), 1))
            painter.drawRect(pill)
            painter.setPen(
                QtGui.QColor(
                    theme.TEXT_MUTED
                    if (dot.total_dwell_s < 0.5 and dot.lookers_count == 0)
                    else theme.TEXT_PRIMARY
                )
            )
            painter.drawText(pill, QtCore.Qt.AlignmentFlag.AlignCenter, lbl)

        # Top-right flat thermal legend bar
        leg_w, leg_h = 308, 22
        leg_rect = QtCore.QRectF(max(vrect.left() + 8, vrect.right() - leg_w - 8), vrect.top() + 8, leg_w, leg_h)
        painter.fillRect(leg_rect, QtGui.QColor("#161920"))
        painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
        painter.drawRect(leg_rect)
        painter.setPen(QtGui.QColor(theme.TEXT_SECONDARY))
        painter.drawText(
            QtCore.QRectF(leg_rect.left() + 7, leg_rect.top(), 145, leg_h),
            QtCore.Qt.AlignmentFlag.AlignVCenter,
            "SHELF HEAT: COLD → HOT",
        )
        stops = ["#64748B", "#06B6D4", "#10B981", "#F59E0B", "#EF4444"]
        sx = leg_rect.right() - (len(stops) * 26) - 6
        for idx, hx in enumerate(stops):
            sw = QtCore.QRectF(sx + idx * 26, leg_rect.top() + 5, 22, 12)
            painter.fillRect(sw, QtGui.QColor(hx))
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
            painter.drawRect(sw)

    def _draw_white_dot_ring(
        self,
        painter: QtGui.QPainter,
        dot: DotVisualState,
        vrect: QtCore.QRectF,
        scale: float,
    ) -> None:
        pt = self._px_to_canvas(dot.x_px, dot.y_px, vrect)
        ring_r = max(10.0, 12.5 * scale)
        ring_rect = QtCore.QRectF(pt.x() - ring_r, pt.y() - ring_r, 2.0 * ring_r, 2.0 * ring_r)

        if dot.is_empty_slot:
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_CORAL), 2, QtCore.Qt.PenStyle.DashLine))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawEllipse(ring_rect)
            return

        # Base dark hairline ring track
        painter.setPen(QtGui.QPen(QtGui.QColor(42, 46, 55, 210), 2))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring_rect)

        # Progress Loading Ring: White -> Amber (1..99%) -> Emerald Green (100%)
        if dot.charge > 0.01:
            arc_col = (
                QtGui.QColor(theme.ACCENT_EMERALD)
                if dot.charge >= 0.99
                else QtGui.QColor(theme.ACCENT_AMBER)
            )
            pen = QtGui.QPen(arc_col, 2.6)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            start_angle_16 = 90 * 16  # 12 o'clock
            span_angle_16 = int(-360 * 16 * min(1.0, dot.charge))
            painter.drawArc(ring_rect, start_angle_16, span_angle_16)

        # Event outer ring pulse (PICK_UP = Emerald/Cyan, PUT_BACK = Coral Red)
        if dot.last_event in ("PICK_UP", "PUT_BACK"):
            p_col = (
                QtGui.QColor(theme.ACCENT_EMERALD)
                if dot.last_event == "PICK_UP"
                else QtGui.QColor(theme.ACCENT_CORAL)
            )
            out_r = ring_r + 4.0
            painter.setPen(QtGui.QPen(p_col, 1.8))
            painter.drawEllipse(QtCore.QRectF(pt.x() - out_r, pt.y() - out_r, 2 * out_r, 2 * out_r))

        # Crisp 4px White Center Dot (#F8FAFC, or Emerald when at 100%)
        dot_fill = QtGui.QColor(theme.ACCENT_EMERALD) if dot.charge >= 0.99 else QtGui.QColor("#F8FAFC")
        painter.setPen(QtGui.QPen(QtGui.QColor("#0F1115"), 1))
        painter.setBrush(dot_fill)
        painter.drawEllipse(pt, 3.0, 3.0)

    def _draw_actor_vision_and_pose(
        self,
        painter: QtGui.QPainter,
        actor: ActorRenderState,
        vrect: QtCore.QRectF,
        scale: float,
        is_focused: bool,
    ) -> None:
        origin_c = self._px_to_canvas(actor.gaze_origin_xy[0], actor.gaze_origin_xy[1], vrect)
        alpha_fill = 46 if is_focused else 28
        alpha_line = 210 if is_focused else 130

        if actor.gaze_mode in ("SPOTLIGHT", "CONE"):
            poly_px = build_3d_beam_polygon_px(
                actor.gaze_origin_xy, actor.gaze_target_xy, actor.gaze_disk_r_px
            )
            pts = [self._px_to_canvas(px, py, vrect) for px, py in poly_px]
            painter.setPen(QtGui.QPen(QtGui.QColor(6, 182, 212, alpha_line), 1.2))
            painter.setBrush(QtGui.QColor(6, 182, 212, alpha_fill))
            painter.drawPolygon(QtGui.QPolygonF(pts))
        elif actor.gaze_mode == "AWAY" and is_focused:
            # Subtle dashed head indicator when facing camera lens (away from shelf)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_SLATE), 1, QtCore.Qt.PenStyle.DashLine))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawEllipse(origin_c, 16.0 * scale, 16.0 * scale)

        # Draw pose keypoints & Virtual Palm markers when clicked in Focus Mode
        if is_focused:
            kp_xy = actor.keypoints_xy
            kp_cf = actor.keypoints_conf
            painter.setPen(QtGui.QPen(QtGui.QColor(6, 182, 212, 165), 1.3))
            for i, j in self._POSE_EDGES:
                if len(kp_cf) > max(i, j) and kp_cf[i] >= 0.20 and kp_cf[j] >= 0.20:
                    p1 = self._px_to_canvas(float(kp_xy[i, 0]), float(kp_xy[i, 1]), vrect)
                    p2 = self._px_to_canvas(float(kp_xy[j, 0]), float(kp_xy[j, 1]), vrect)
                    painter.drawLine(p1, p2)

            for idx in (0, 1, 2, 3, 4, 5, 6, 9, 10):
                if len(kp_cf) > idx and kp_cf[idx] >= 0.20:
                    p = self._px_to_canvas(float(kp_xy[idx, 0]), float(kp_xy[idx, 1]), vrect)
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor(theme.ACCENT_CYAN))
                    painter.drawEllipse(p, 2.5, 2.5)

            # Virtual Palm points (Emerald crosshairs)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_EMERALD), 1.5))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            for px, py in actor.palms_xy:
                pc = self._px_to_canvas(px, py, vrect)
                painter.drawEllipse(pc, 5.0, 5.0)

    def _draw_actor_box(
        self,
        painter: QtGui.QPainter,
        actor: ActorRenderState,
        vrect: QtCore.QRectF,
        is_focused: bool,
    ) -> None:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        x1, y1, x2, y2 = actor.bbox_xyxy
        tl = self._px_to_canvas(x1, y1, vrect)
        br = self._px_to_canvas(x2, y2, vrect)
        brect = QtCore.QRectF(tl, br)

        if actor.is_staff:
            pen = QtGui.QPen(QtGui.QColor(theme.ACCENT_SLATE), 1, QtCore.Qt.PenStyle.DashLine)
            tag_bg = QtGui.QColor("#1E222B")
            tag_fg = QtGui.QColor(theme.ACCENT_SLATE)
            label = f"#{actor.track_id} STAFF"
        elif is_focused:
            pen = QtGui.QPen(QtGui.QColor(theme.ACCENT_CYAN), 2)
            tag_bg = QtGui.QColor(theme.ACCENT_CYAN)
            tag_fg = QtGui.QColor("#0F1115")
            label = f"#{actor.track_id} • {actor.action_state} • {actor.facing_stay_s:.1f}s"
        else:
            state_colors = {
                "PICK-UP": theme.ACCENT_EMERALD,
                "PUT-BACK": theme.ACCENT_CORAL,
                "LOOKING": theme.ACCENT_CYAN,
                "CROUCHING": theme.ACCENT_AMBER,
            }
            col_hex = state_colors.get(actor.action_state, "#475569")
            pen = QtGui.QPen(QtGui.QColor(col_hex), 1)
            tag_bg = QtGui.QColor("#161920")
            tag_fg = QtGui.QColor(col_hex if col_hex != "#475569" else theme.TEXT_SECONDARY)
            label = f"#{actor.track_id}" if actor.action_state == "PASSING" else f"#{actor.track_id} {actor.action_state}"

        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(brect)

        # Flat crisp header tag pill
        font = QtGui.QFont("Consolas", 8)
        font.setBold(True)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(label) + 10
        th = 15
        ty = max(vrect.top(), tl.y() - th)
        pill = QtCore.QRectF(tl.x(), ty, tw, th)
        painter.fillRect(pill, tag_bg)
        painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
        painter.drawRect(pill)
        painter.setPen(tag_fg)
        painter.drawText(pill, QtCore.Qt.AlignmentFlag.AlignCenter, label)

    def _draw_active_tool_feedback(self, painter: QtGui.QPainter, vrect: QtCore.QRectF) -> None:
        if self.tool_mode == "inspect":
            return
        prompts = {
            "add_dot": "MODE: Click shelf to place White Dot  |  Right-click existing dot to Edit/Delete",
            "calibrate_shelf": f"MODE: Click 4 Shelf Corners [TL, TR, BR, BL] ({len(self._pending_pts_norm)}/4)",
            "enroll_staff": "MODE: Click any Staff member on video to enroll uniform color profile",
        }
        banner = QtCore.QRectF(vrect.left() + 8, vrect.top() + 8, min(vrect.width() - 16, 540), 22)
        painter.fillRect(banner, QtGui.QColor("#161920"))
        painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_CYAN), 1))
        painter.drawRect(banner)
        font = QtGui.QFont("Segoe UI", 9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(theme.ACCENT_CYAN))
        painter.drawText(banner.adjusted(8, 0, -8, 0), QtCore.Qt.AlignmentFlag.AlignVCenter, prompts[self.tool_mode])

        if self._pending_pts_norm:
            pts_c = [
                self._px_to_canvas(p[0] * self._frame_w, p[1] * self._frame_h, vrect)
                for p in self._pending_pts_norm
            ]
            if self._hover_norm is not None:
                pts_c.append(
                    self._px_to_canvas(
                        self._hover_norm[0] * self._frame_w,
                        self._hover_norm[1] * self._frame_h,
                        vrect,
                    )
                )
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT_AMBER), 1.5))
            for i in range(len(pts_c) - 1):
                painter.drawLine(pts_c[i], pts_c[i + 1])
            for p in pts_c[:-1]:
                painter.setBrush(QtGui.QColor(theme.ACCENT_AMBER))
                painter.drawEllipse(p, 3.5, 3.5)
