"""Tab 1 Primary Workspace: Shelf-Level Vision Cone, White-Dot Loading & Tag Analytics."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from app.core.f1_engine import ActorRenderState, FrameProcessResult, ShelfAnalyticsEngine
from app.core.geometry import ShelfPlaneMapper
from app.core.store_schema import GoodsDot, StoreConfig
from app.core.video_worker import F1VideoWorker
from app.ui import theme
from app.ui.dialogs import GoodsDotDialog, RtspSourceDialog
from app.ui.video_canvas import F1VideoCanvas


class _NumericSortItem(QtWidgets.QTableWidgetItem):
    """Table item that sorts numerically rather than lexicographically."""

    def __init__(self, text: str, sort_val: float) -> None:
        super().__init__(text)
        self._sort_val = sort_val

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        if isinstance(other, _NumericSortItem):
            return self._sort_val < other._sort_val
        return super().__lt__(other)


class AESBarDelegate(QtWidgets.QStyledItemDelegate):
    """Renders flat inline horizontal AES progress bar + tabular monospace score inside table cells."""

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        painter.save()
        bg = QtGui.QColor("#132A33") if (option.state & QtWidgets.QStyle.StateFlag.State_Selected) else QtGui.QColor(theme.BG_BASE)
        painter.fillRect(option.rect, bg)

        val = float(index.data(QtCore.Qt.ItemDataRole.UserRole) or 0.0)
        pct = max(0.0, min(1.0, val / 100.0))

        bar_area = option.rect.adjusted(5, 5, -42, -5)
        painter.fillRect(bar_area, QtGui.QColor(theme.BG_CARD))
        painter.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_HAIRLINE), 1))
        painter.drawRect(bar_area)

        fill_w = int(bar_area.width() * pct)
        if fill_w > 0:
            bar_col = (
                QtGui.QColor(theme.ACCENT_EMERALD)
                if val >= 60.0
                else (QtGui.QColor(theme.ACCENT_CYAN) if val >= 30.0 else QtGui.QColor(theme.ACCENT_AMBER))
            )
            painter.fillRect(
                QtCore.QRect(bar_area.left() + 1, bar_area.top() + 1, max(0, fill_w - 1), bar_area.height() - 1),
                bar_col,
            )

        font = QtGui.QFont("Consolas", 9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(theme.TEXT_PRIMARY))
        txt_rect = QtCore.QRect(bar_area.right() + 4, option.rect.top(), 36, option.rect.height())
        painter.drawText(txt_rect, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, f"{val:.0f}")
        painter.restore()


class Tab1ShelfView(QtWidgets.QWidget):
    """Complete Function 1 Workspace (65% Video + Transport | 35% Dense Analytics Sidebar)."""

    config_mutated = QtCore.Signal()
    telemetry_updated = QtCore.Signal(float, str, str)  # (fps, device_str, source_str)
    toast_message = QtCore.Signal(str)

    def __init__(
        self,
        engine: ShelfAnalyticsEngine,
        worker: F1VideoWorker,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.worker = worker
        self._last_table_refresh_t: float = 0.0
        self._last_frame_bgr: np.ndarray | None = None

        self._build_ui()
        self._connect_signals()
        self.sync_controls_from_config(self.engine.config)

    def _build_ui(self) -> None:
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(True)
        root.addWidget(self.splitter)

        # ================= LEFT / CENTER MAIN CANVAS (65%) =================
        left_pane = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.canvas = F1VideoCanvas()
        left_layout.addWidget(self.canvas, stretch=1)

        # Slim flat transport & authoring bar
        transport = QtWidgets.QFrame()
        transport.setObjectName("TransportBar")
        transport.setFixedHeight(38)
        t_lay = QtWidgets.QHBoxLayout(transport)
        t_lay.setContentsMargins(8, 4, 8, 4)
        t_lay.setSpacing(6)

        self.play_btn = QtWidgets.QPushButton("Pause")
        self.play_btn.setCheckable(True)
        self.play_btn.setFixedWidth(62)

        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.setMinimumWidth(155)
        self.source_combo.addItems(
            [
                "Source: Synthetic Demo",
                "Source: Video File (.mp4)...",
                "Source: Webcam (0)",
                "Source: RTSP Stream...",
            ]
        )

        # Exclusive tool mode buttons
        self.tool_group = QtWidgets.QButtonGroup(self)
        self.tool_group.setExclusive(True)

        self.btn_inspect = self._make_tool_btn("Inspect (#ID)", checked=True)
        self.btn_add_dot = self._make_tool_btn("+ Goods Dot")
        self.btn_auto_dots = QtWidgets.QPushButton("Auto-Detect Dots")
        self.btn_calib_shelf = self._make_tool_btn("4-Corner Shelf")
        self.btn_enroll_staff = self._make_tool_btn("Enroll Staff")

        for idx, b in enumerate(
            [self.btn_inspect, self.btn_add_dot, self.btn_calib_shelf, self.btn_enroll_staff]
        ):
            self.tool_group.addButton(b, idx)

        self.btn_overlays = QtWidgets.QPushButton("Overlays: Clean Focus")
        self.btn_toggle_panel = QtWidgets.QPushButton("Hide Inspector")

        t_lay.addWidget(self.play_btn)
        t_lay.addWidget(self.source_combo)
        t_lay.addSpacing(4)
        t_lay.addWidget(self.btn_inspect)
        t_lay.addWidget(self.btn_add_dot)
        t_lay.addWidget(self.btn_auto_dots)
        t_lay.addWidget(self.btn_calib_shelf)
        t_lay.addWidget(self.btn_enroll_staff)
        t_lay.addStretch(1)
        t_lay.addWidget(self.btn_overlays)
        t_lay.addWidget(self.btn_toggle_panel)

        left_layout.addWidget(transport)
        self.splitter.addWidget(left_pane)

        # ================= RIGHT DENSE DATA ANALYSIS PANEL (35%) =================
        self.right_panel = QtWidgets.QFrame()
        self.right_panel.setObjectName("SidePanel")
        self.right_panel.setMinimumWidth(360)
        r_lay = QtWidgets.QVBoxLayout(self.right_panel)
        r_lay.setContentsMargins(8, 8, 8, 8)
        r_lay.setSpacing(7)

        # 1. Selected Customer Inspector Card
        insp_card = QtWidgets.QFrame()
        insp_card.setObjectName("FlatCard")
        ic_lay = QtWidgets.QVBoxLayout(insp_card)
        ic_lay.setContentsMargins(8, 6, 8, 6)
        ic_lay.setSpacing(4)

        ic_hdr = QtWidgets.QHBoxLayout()
        hdr_lbl = QtWidgets.QLabel("SELECTED CUSTOMER INSPECTOR")
        hdr_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 10px; font-weight: 700;")
        self.lbl_insp_timer = QtWidgets.QLabel("00:00.0s")
        self.lbl_insp_timer.setStyleSheet(
            f"color: {theme.ACCENT_CYAN}; font-family: {theme.FONT_MONO}; font-size: 13px; font-weight: 700;"
        )
        ic_hdr.addWidget(hdr_lbl)
        ic_hdr.addStretch(1)
        ic_hdr.addWidget(self.lbl_insp_timer)
        ic_lay.addLayout(ic_hdr)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)

        self.val_id = self._make_mono_val("Click #ID on Video")
        self.val_role = self._make_mono_val("—")
        self.val_action = self._make_mono_val("—")
        self.val_pose_tier = self._make_mono_val("—")
        self.val_targets = QtWidgets.QLabel("None (Background Crowd Clean View)")
        self.val_targets.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 11px;")
        self.val_targets.setWordWrap(True)

        grid.addWidget(self._make_dim_key("Actor ID:"), 0, 0)
        grid.addWidget(self.val_id, 0, 1)
        grid.addWidget(self._make_dim_key("Role:"), 0, 2)
        grid.addWidget(self.val_role, 0, 3)

        grid.addWidget(self._make_dim_key("Action:"), 1, 0)
        grid.addWidget(self.val_action, 1, 1)
        grid.addWidget(self._make_dim_key("Gaze / Band:"), 1, 2)
        grid.addWidget(self.val_pose_tier, 1, 3)

        grid.addWidget(self._make_dim_key("Target Goods:"), 2, 0)
        grid.addWidget(self.val_targets, 2, 1, 1, 3)
        ic_lay.addLayout(grid)

        # Registered Staff Uniform Swatches row
        staff_row = QtWidgets.QHBoxLayout()
        staff_row.setSpacing(5)
        self.lbl_staff_info = QtWidgets.QLabel("Staff Filter: ArUco #0-49 ON")
        self.lbl_staff_info.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 10px;")
        self.swatch_container = QtWidgets.QHBoxLayout()
        self.swatch_container.setSpacing(3)
        staff_row.addWidget(self.lbl_staff_info)
        staff_row.addLayout(self.swatch_container)
        staff_row.addStretch(1)
        ic_lay.addLayout(staff_row)

        r_lay.addWidget(insp_card)

        # 2. Retail Attention Funnel KPI Strip (4 compact metric tiles)
        kpi_row = QtWidgets.QHBoxLayout()
        kpi_row.setSpacing(5)
        self.kpi_passers = self._make_kpi_tile("PASSERSBY", "0", "Non-staff traffic", theme.TEXT_PRIMARY)
        self.kpi_lookers = self._make_kpi_tile("LOOKERS", "0", "0.0% Attraction", theme.ACCENT_CYAN)
        self.kpi_engaged = self._make_kpi_tile("5.0s ENGAGED", "0", "100% Ring Fill", theme.ACCENT_AMBER)
        self.kpi_pickups = self._make_kpi_tile("PICK-UPS", "0", "0.0% Conv | 0 Put-Back", theme.ACCENT_EMERALD)
        for tile_frame, _, _, _ in (self.kpi_passers, self.kpi_lookers, self.kpi_engaged, self.kpi_pickups):
            kpi_row.addWidget(tile_frame, stretch=1)
        r_lay.addLayout(kpi_row)

        # 3. Structured Element Tag Leaderboard (Sortable Dense Data Table)
        lb_hdr = QtWidgets.QHBoxLayout()
        lb_title = QtWidgets.QLabel("ELEMENT TAG & GOODS LEADERBOARD")
        lb_title.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 10px; font-weight: 700;")
        self.group_combo = QtWidgets.QComboBox()
        self.group_combo.addItems(["All Tags", "Category", "Visual Cue", "Placement/Promo", "Individual Goods"])
        lb_hdr.addWidget(lb_title)
        lb_hdr.addStretch(1)
        lb_hdr.addWidget(self.group_combo)
        r_lay.addLayout(lb_hdr)

        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Element Tag", "Lookers", "Avg Dwell", "Picks (Ret)", "AES", "Quadrant"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.setItemDelegateForColumn(4, AESBarDelegate(self.table))

        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for col, w_px in ((1, 56), (2, 66), (3, 72), (4, 100), (5, 96)):
            hh.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(col, w_px)
        r_lay.addWidget(self.table, stretch=1)

        # 4. Live Interaction Event Log (Compact Strip)
        ev_card = QtWidgets.QFrame()
        ev_card.setObjectName("FlatCard")
        ev_lay = QtWidgets.QVBoxLayout(ev_card)
        ev_lay.setContentsMargins(6, 4, 6, 4)
        ev_lay.setSpacing(2)
        ev_lbl = QtWidgets.QLabel("RECENT INTERACTION EVENTS")
        ev_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 9px; font-weight: 700;")
        self.event_list_lbl = QtWidgets.QLabel("Awaiting shopper gaze / wrist reach events...")
        self.event_list_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-family: {theme.FONT_MONO}; font-size: 10px;")
        self.event_list_lbl.setMinimumHeight(46)
        self.event_list_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        ev_lay.addWidget(ev_lbl)
        ev_lay.addWidget(self.event_list_lbl)
        r_lay.addWidget(ev_card)

        # 5. Compact Parameter Controls (Collapsible Accordion)
        self.btn_accordion = QtWidgets.QPushButton("▼  PARAMETER CONTROLS (GAZE / VELOCITY / RING TIMER)")
        self.btn_accordion.setCheckable(True)
        self.btn_accordion.setChecked(True)
        self.btn_accordion.setStyleSheet("text-align: left; font-size: 10px; font-weight: 700; padding: 5px 8px;")
        r_lay.addWidget(self.btn_accordion)

        self.param_frame = QtWidgets.QFrame()
        self.param_frame.setObjectName("FlatCard")
        p_grid = QtWidgets.QGridLayout(self.param_frame)
        p_grid.setContentsMargins(8, 6, 8, 6)
        p_grid.setHorizontalSpacing(8)
        p_grid.setVerticalSpacing(4)

        self.sl_conf, self.lbl_conf = self._add_slider_row(p_grid, 0, "Keypoint Conf", 10, 65, 20, "0.20")
        self.sl_reach, self.lbl_reach = self._add_slider_row(p_grid, 1, "Vision Reach", 100, 450, 250, "250px")
        self.sl_vel, self.lbl_vel = self._add_slider_row(p_grid, 2, "Stop Velocity", 20, 150, 65, "65px/s")
        self.sl_ring, self.lbl_ring = self._add_slider_row(p_grid, 3, "Ring Fill Time", 20, 100, 50, "5.0s")
        r_lay.addWidget(self.param_frame)

        self.splitter.addWidget(self.right_panel)
        self.splitter.setStretchFactor(0, 65)
        self.splitter.setStretchFactor(1, 35)
        self.splitter.setSizes([860, 460])

    @staticmethod
    def _make_tool_btn(text: str, checked: bool = False) -> QtWidgets.QPushButton:
        btn = QtWidgets.QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        return btn

    @staticmethod
    def _make_dim_key(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 10px;")
        return lbl

    @staticmethod
    def _make_mono_val(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-family: {theme.FONT_MONO}; font-size: 11px; font-weight: 600;")
        return lbl

    @staticmethod
    def _make_kpi_tile(
        title: str, val_str: str, sub_str: str, accent_hex: str
    ) -> tuple[QtWidgets.QFrame, QtWidgets.QLabel, QtWidgets.QLabel, QtWidgets.QLabel]:
        tile = QtWidgets.QFrame()
        tile.setObjectName("KpiTile")
        lay = QtWidgets.QVBoxLayout(tile)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(1)

        t_lbl = QtWidgets.QLabel(title)
        t_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 9px; font-weight: 700;")

        v_lbl = QtWidgets.QLabel(val_str)
        v_lbl.setStyleSheet(
            f"color: {accent_hex}; font-family: {theme.FONT_MONO}; font-size: 16px; font-weight: 700;"
        )

        s_lbl = QtWidgets.QLabel(sub_str)
        s_lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-family: {theme.FONT_MONO}; font-size: 9px;")

        lay.addWidget(t_lbl)
        lay.addWidget(v_lbl)
        lay.addWidget(s_lbl)
        return (tile, t_lbl, v_lbl, s_lbl)

    @staticmethod
    def _add_slider_row(
        grid: QtWidgets.QGridLayout,
        row: int,
        title: str,
        min_v: int,
        max_v: int,
        init_v: int,
        init_txt: str,
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        name_lbl = QtWidgets.QLabel(title)
        name_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 10px;")
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(init_v)
        val_lbl = QtWidgets.QLabel(init_txt)
        val_lbl.setFixedWidth(50)
        val_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        val_lbl.setStyleSheet(f"color: {theme.ACCENT_CYAN}; font-family: {theme.FONT_MONO}; font-size: 10px;")
        grid.addWidget(name_lbl, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(val_lbl, row, 2)
        return (slider, val_lbl)

    def _connect_signals(self) -> None:
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.status_message.connect(self.toast_message.emit)

        self.play_btn.toggled.connect(self._on_play_toggled)
        self.source_combo.activated.connect(self._on_source_selected)

        self.btn_inspect.clicked.connect(lambda: self.canvas.set_tool_mode("inspect"))
        self.btn_add_dot.clicked.connect(lambda: self.canvas.set_tool_mode("add_dot"))
        self.btn_calib_shelf.clicked.connect(lambda: self.canvas.set_tool_mode("calibrate_shelf"))
        self.btn_enroll_staff.clicked.connect(lambda: self.canvas.set_tool_mode("enroll_staff"))
        self.btn_auto_dots.clicked.connect(self._on_auto_detect_dots)

        self.btn_overlays.clicked.connect(self._on_cycle_overlays)
        self.btn_toggle_panel.clicked.connect(self._on_toggle_panel)

        self.canvas.actor_clicked.connect(self._on_actor_clicked)
        self.canvas.dot_add_requested.connect(self._on_dot_add_requested)
        self.canvas.dot_edit_requested.connect(self._on_dot_edit_requested)
        self.canvas.shelf_quad_completed.connect(self._on_shelf_quad_completed)
        self.canvas.staff_enroll_clicked.connect(self._on_staff_enroll_clicked)

        self.group_combo.currentTextChanged.connect(self._on_group_changed)
        self.btn_accordion.toggled.connect(self._on_accordion_toggled)

        self.sl_conf.valueChanged.connect(self._on_params_changed)
        self.sl_reach.valueChanged.connect(self._on_params_changed)
        self.sl_vel.valueChanged.connect(self._on_params_changed)
        self.sl_ring.valueChanged.connect(self._on_params_changed)

    def sync_controls_from_config(self, config: StoreConfig) -> None:
        p = config.f1_params
        for sl in (self.sl_conf, self.sl_reach, self.sl_vel, self.sl_ring):
            sl.blockSignals(True)
        self.sl_conf.setValue(int(round(p.kp_conf * 100)))
        self.sl_reach.setValue(int(round(p.vision_reach_px)))
        self.sl_vel.setValue(int(round(p.stop_look_vel_px_s)))
        self.sl_ring.setValue(int(round(p.ring_fill_duration_s * 10)))
        for sl in (self.sl_conf, self.sl_reach, self.sl_vel, self.sl_ring):
            sl.blockSignals(False)
        self._refresh_param_labels()
        self._refresh_swatches()

    def _refresh_param_labels(self) -> None:
        p = self.engine.config.f1_params
        self.lbl_conf.setText(f"{p.kp_conf:.2f}")
        self.lbl_reach.setText(f"{int(p.vision_reach_px)}px")
        self.lbl_vel.setText(f"{int(p.stop_look_vel_px_s)}px/s")
        self.lbl_ring.setText(f"{p.ring_fill_duration_s:.1f}s")
        self.kpi_engaged[1].setText(f"{p.ring_fill_duration_s:.1f}s ENGAGED")

    def _refresh_swatches(self) -> None:
        while self.swatch_container.count():
            item = self.swatch_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for hex_col in self.engine.config.staff_profile.uniform_rgb_swatches[-5:]:
            sw = QtWidgets.QFrame()
            sw.setFixedSize(12, 12)
            sw.setStyleSheet(f"background-color: {hex_col}; border: 1px solid {theme.BORDER_HAIRLINE};")
            self.swatch_container.addWidget(sw)

    def _on_play_toggled(self, paused: bool) -> None:
        self.worker.set_paused(paused)
        self.play_btn.setText("Resume" if paused else "Pause")

    def _on_source_selected(self, idx: int) -> None:
        if idx == 0:
            self.worker.change_source("synthetic://aisle_demo")
            self.toast_message.emit("Switched to Synthetic Store Aisle Demo.")
        elif idx == 1:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select Aisle Video File", "", "Video Files (*.mp4 *.avi *.mkv *.mov)"
            )
            if path:
                self.worker.change_source(path)
                self.toast_message.emit(f"Loaded video: {Path(path).name}")
        elif idx == 2:
            self.worker.change_source("0")
            self.toast_message.emit("Switched to Webcam (0) with CUDA FP16 yolo11n-pose.")
        elif idx == 3:
            dlg = RtspSourceDialog(self)
            if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted and dlg.stream_url():
                self.worker.change_source(dlg.stream_url())
                self.toast_message.emit(f"Connecting RTSP: {dlg.stream_url()}")

    def _on_cycle_overlays(self) -> None:
        txt = self.canvas.cycle_overlay_mode()
        self.btn_overlays.setText(txt)

    def _on_toggle_panel(self) -> None:
        vis = not self.right_panel.isVisible()
        self.right_panel.setVisible(vis)
        self.btn_toggle_panel.setText("Hide Inspector" if vis else "Show Inspector")

    def _on_actor_clicked(self, track_id: int | None) -> None:
        self.engine.focused_track_id = track_id
        self.canvas.focused_track_id = track_id
        self.canvas.update()

    def _on_dot_add_requested(self, xn: float, yn: float) -> None:
        shelf = self.engine.config.shelves[0] if self.engine.config.shelves else None
        mapper = ShelfPlaneMapper(shelf, 1280, 720)
        tier = mapper.auto_placement_tier(xn, yn)
        dlg = GoodsDotDialog(self, suggested_tier=tier)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            name, tags = dlg.values()
            new_dot = GoodsDot(
                dot_id=f"dot_{int(time.time() * 1000)}",
                shelf_id=shelf.shelf_id if shelf else "shelf_a",
                name=name,
                x_norm=xn,
                y_norm=yn,
                tags=tags,
            )
            self.engine.config.goods_dots.append(new_dot)
            self.config_mutated.emit()
            self.toast_message.emit(f"Added White Dot: {name} ({tags.placement_promo})")

    def _on_dot_edit_requested(self, dot_id: str) -> None:
        target = next((d for d in self.engine.config.goods_dots if d.dot_id == dot_id), None)
        if target is None:
            return
        dlg = GoodsDotDialog(self, existing=target)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            if dlg.deleted:
                self.engine.config.goods_dots = [d for d in self.engine.config.goods_dots if d.dot_id != dot_id]
                self.toast_message.emit(f"Deleted dot: {target.name}")
            else:
                name, tags = dlg.values()
                target.name = name
                target.tags = tags
                self.toast_message.emit(f"Updated dot: {name}")
            self.config_mutated.emit()

    def _on_auto_detect_dots(self) -> None:
        dots, msg = self.worker.auto_detect_shelf_dots(self.engine.config)
        if dots:
            self.engine.config.goods_dots = dots
            self.config_mutated.emit()
        self.toast_message.emit(msg)

    def _on_shelf_quad_completed(self, quad_norm: list[list[float]]) -> None:
        if not self.engine.config.shelves:
            return
        shelf = self.engine.config.shelves[0]
        shelf.f1_quad_norm = quad_norm
        # Auto-recompute vertical tier tag on non-promo dots using new planar homography
        mapper = ShelfPlaneMapper(shelf, 1280, 720)
        for d in self.engine.config.goods_dots:
            base_tier = mapper.auto_placement_tier(d.x_norm, d.y_norm)
            has_promo = "Promo" in d.tags.placement_promo
            d.tags.placement_promo = f"{base_tier} + Promo Tag" if has_promo else base_tier
        self.btn_inspect.setChecked(True)
        self.canvas.set_tool_mode("inspect")
        self.config_mutated.emit()
        self.toast_message.emit("4-Corner Shelf Homography & Floor Depth Strips calibrated.")

    def _on_staff_enroll_clicked(self, track_id: int) -> None:
        frame, actors = self.worker.latest_frame_and_actors()
        if frame is None:
            return
        hex_col = self.engine.enroll_staff_from_actor(frame, track_id, actors)
        self.btn_inspect.setChecked(True)
        self.canvas.set_tool_mode("inspect")
        if hex_col:
            self._refresh_swatches()
            self.config_mutated.emit()
            self.toast_message.emit(f"Enrolled #{track_id} uniform ({hex_col}) into Staff exclusion filter.")

    def _on_group_changed(self, text: str) -> None:
        self.engine.leaderboard_group_mode = text
        self._last_table_refresh_t = 0.0

    def _on_accordion_toggled(self, expanded: bool) -> None:
        self.param_frame.setVisible(expanded)
        arrow = "▼" if expanded else "▶"
        self.btn_accordion.setText(f"{arrow}  PARAMETER CONTROLS (GAZE / VELOCITY / RING TIMER)")

    def _on_params_changed(self) -> None:
        p = self.engine.config.f1_params
        p.kp_conf = round(self.sl_conf.value() / 100.0, 2)
        p.pose_conf = max(0.15, p.kp_conf)
        p.vision_reach_px = float(self.sl_reach.value())
        p.stop_look_vel_px_s = float(self.sl_vel.value())
        p.ring_fill_duration_s = round(self.sl_ring.value() / 10.0, 1)
        self._refresh_param_labels()
        self.config_mutated.emit()

    @QtCore.Slot(object, object, float, str)
    def _on_frame_ready(self, frame_bgr: np.ndarray, result: FrameProcessResult, fps: float, dev: str) -> None:
        self._last_frame_bgr = frame_bgr
        self.canvas.update_frame(frame_bgr, result, self.engine.focused_track_id)
        self._update_inspector_card(result.actors)
        self._update_kpis(result)

        now = time.perf_counter()
        if (now - self._last_table_refresh_t) >= 0.30:
            self._last_table_refresh_t = now
            self._populate_leaderboard(result)
            self._populate_events(result)

        self.telemetry_updated.emit(fps, dev, self.worker.source)

    def _update_inspector_card(self, actors: list[ActorRenderState]) -> None:
        fid = self.engine.focused_track_id
        target = next((a for a in actors if a.track_id == fid), None) if fid is not None else None
        if target is None:
            self.val_id.setText("None (Click #ID)")
            self.val_role.setText("—")
            self.val_action.setText("—")
            self.val_pose_tier.setText("—")
            self.val_targets.setText("Click any shopper box to lock Focus Mode")
            self.lbl_insp_timer.setText("00:00.0s")
            return

        mins = int(target.facing_stay_s // 60)
        secs = target.facing_stay_s % 60.0
        self.lbl_insp_timer.setText(f"{mins:02d}:{secs:04.1f}s")
        self.val_id.setText(f"#{target.track_id}")
        self.val_role.setText(target.role_label)
        self.val_action.setText(target.action_state)
        self.val_pose_tier.setText(f"{target.gaze_tier} • {target.depth_band}")
        self.val_targets.setText(", ".join(target.active_target_names) if target.active_target_names else "Scanning / None")

    def _update_kpis(self, result: FrameProcessResult) -> None:
        snap = result.analytics
        self.kpi_passers[2].setText(str(snap.passersby_count))
        self.kpi_passers[3].setText(f"{snap.excluded_staff_count} Staff Filtered")

        self.kpi_lookers[2].setText(str(snap.lookers_count))
        self.kpi_lookers[3].setText(f"{snap.attraction_pct:.1f}% Attraction")

        self.kpi_engaged[2].setText(str(snap.engaged_count))
        self.kpi_engaged[3].setText("100% Ring Fill")

        self.kpi_pickups[2].setText(str(snap.pickups_count))
        self.kpi_pickups[3].setText(f"{snap.conversion_pct:.1f}% Conv | {snap.putbacks_count} Ret")

    def _populate_leaderboard(self, result: FrameProcessResult) -> None:
        rows = result.analytics.leaderboard
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))

        quad_colors = {
            "Star Performer": theme.ACCENT_EMERALD,
            "Hidden Gem": theme.ACCENT_CYAN,
            "Friction Trap": theme.ACCENT_CORAL,
            "Dead Space": theme.TEXT_MUTED,
            "Awaiting Traffic": theme.TEXT_SECONDARY,
        }

        mono_font = QtGui.QFont("Consolas", 9)
        for r_idx, row in enumerate(rows):
            self.table.setRowHeight(r_idx, 24)

            it_key = QtWidgets.QTableWidgetItem(row.key)
            it_look = _NumericSortItem(str(row.lookers), float(row.lookers))
            it_look.setFont(mono_font)
            it_look.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)

            it_dwell = _NumericSortItem(f"{row.avg_dwell_s:.1f}s", row.avg_dwell_s)
            it_dwell.setFont(mono_font)
            it_dwell.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)

            pick_txt = f"{row.pick_ups} ({row.put_backs})" if row.put_backs > 0 else str(row.pick_ups)
            it_pick = _NumericSortItem(pick_txt, float(row.pick_ups))
            it_pick.setFont(mono_font)
            it_pick.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)

            it_aes = _NumericSortItem("", row.aes_score)
            it_aes.setData(QtCore.Qt.ItemDataRole.UserRole, row.aes_score)

            it_quad = QtWidgets.QTableWidgetItem(row.quadrant)
            it_quad.setForeground(QtGui.QColor(quad_colors.get(row.quadrant, theme.TEXT_SECONDARY)))

            self.table.setItem(r_idx, 0, it_key)
            self.table.setItem(r_idx, 1, it_look)
            self.table.setItem(r_idx, 2, it_dwell)
            self.table.setItem(r_idx, 3, it_pick)
            self.table.setItem(r_idx, 4, it_aes)
            self.table.setItem(r_idx, 5, it_quad)

        self.table.setSortingEnabled(True)

    def _populate_events(self, result: FrameProcessResult) -> None:
        evs = result.analytics.recent_events[:3]
        if not evs:
            self.event_list_lbl.setText("Awaiting shopper gaze / wrist reach events...")
            return
        lines = [
            f"{ev.timestamp_s:05.1f}s | #{ev.track_id:<3d} | {ev.event_type:<12s} | {ev.dot_name}"
            for ev in evs
        ]
        self.event_list_lbl.setText("\n".join(lines))
