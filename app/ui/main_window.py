"""Global Application Shell: 36px Slim Top Bar, 3-Tab Switcher, Preset Sync & 24px Telemetry Bar."""

from __future__ import annotations

import datetime
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app.core.f1_engine import ShelfAnalyticsEngine
from app.core.store_schema import (
    StoreConfig,
    build_default_preset,
    export_analytics_csv,
    load_store_config,
    save_store_config,
)
from app.core.video_worker import F1VideoWorker
from app.ui import theme
from app.ui.placeholder_views import create_tab2_placeholder, create_tab3_placeholder
from app.ui.tab1_shelf_view import Tab1ShelfView


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = ROOT_DIR / "configs"
EXPORT_DIR = ROOT_DIR / "exports"


class MainWindow(QtWidgets.QMainWindow):
    """Main Pro-Workspace Desktop Window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Retail Visual Attention, Interaction & Spatial Analytics System (v2)")
        self.resize(1366, 780)
        self.setMinimumSize(1024, 620)

        self._preset_paths = {
            "7-Eleven": CONFIG_DIR / "store_7eleven.json",
            "99 Speedmart": CONFIG_DIR / "store_99speedmart.json",
        }
        self._ensure_preset_files()

        self._active_brand = "7-Eleven"
        self.config: StoreConfig = load_store_config(self._preset_paths[self._active_brand])
        self.engine = ShelfAnalyticsEngine(self.config)
        initial_src = self.config.cameras[0].source if self.config.cameras else "synthetic://aisle_demo"
        self.worker = F1VideoWorker(self.engine, source=initial_src)

        self._build_shell()
        self._connect_shell()
        self.worker.start()

    def _ensure_preset_files(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        for brand, path in self._preset_paths.items():
            if not path.exists():
                cfg = build_default_preset(brand)  # type: ignore[arg-type]
                save_store_config(cfg, path)

    def _build_shell(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        v_lay = QtWidgets.QVBoxLayout(central)
        v_lay.setContentsMargins(0, 0, 0, 0)
        v_lay.setSpacing(0)

        # ================= SLIM TOP BAR (36px height) =================
        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(36)
        tb_lay = QtWidgets.QHBoxLayout(top_bar)
        tb_lay.setContentsMargins(10, 0, 10, 0)
        tb_lay.setSpacing(8)

        app_badge = QtWidgets.QLabel("RETAIL ANALYTICS v2")
        app_badge.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-family: {theme.FONT_MONO}; font-size: 11px; font-weight: 700;"
        )
        tb_lay.addWidget(app_badge)
        tb_lay.addSpacing(8)

        # Compact 3-tab workspace switcher
        self.tab_group = QtWidgets.QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.btn_tab1 = self._make_tab_btn("1. Shelf Gaze & Tags", checked=True)
        self.btn_tab2 = self._make_tab_btn("2. Ceiling Heatmap")
        self.btn_tab3 = self._make_tab_btn("3. Store Floorplan & CCTV")
        for idx, b in enumerate((self.btn_tab1, self.btn_tab2, self.btn_tab3)):
            self.tab_group.addButton(b, idx)
            tb_lay.addWidget(b)

        tb_lay.addStretch(1)

        preset_lbl = QtWidgets.QLabel("Store Preset:")
        preset_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 11px;")
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItems(["7-Eleven", "99 Speedmart"])
        self.preset_combo.setFixedWidth(125)

        self.btn_reset_stats = QtWidgets.QPushButton("Reset Funnel")
        self.btn_export = QtWidgets.QPushButton("Export Report (CSV/PNG)")
        self.btn_export.setObjectName("PrimaryBtn")

        tb_lay.addWidget(preset_lbl)
        tb_lay.addWidget(self.preset_combo)
        tb_lay.addWidget(self.btn_reset_stats)
        tb_lay.addWidget(self.btn_export)
        v_lay.addWidget(top_bar)

        # ================= MAIN STACKED WORKSPACE =================
        self.stack = QtWidgets.QStackedWidget()
        self.tab1 = Tab1ShelfView(self.engine, self.worker, self)
        self.tab2 = create_tab2_placeholder()
        self.tab3 = create_tab3_placeholder()
        self.stack.addWidget(self.tab1)
        self.stack.addWidget(self.tab2)
        self.stack.addWidget(self.tab3)
        v_lay.addWidget(self.stack, stretch=1)

        # ================= BOTTOM TELEMETRY STATUS BAR (24px height) =================
        status_bar = QtWidgets.QFrame()
        status_bar.setObjectName("StatusBar")
        status_bar.setFixedHeight(24)
        sb_lay = QtWidgets.QHBoxLayout(status_bar)
        sb_lay.setContentsMargins(10, 0, 10, 0)
        sb_lay.setSpacing(14)

        self.st_gpu = self._make_status_lbl("GPU: Initializing...", theme.ACCENT_EMERALD)
        self.st_fps = self._make_status_lbl("FPS: --.-", theme.ACCENT_CYAN)
        self.st_src = self._make_status_lbl(f"Source: {self.worker.source}", theme.TEXT_SECONDARY)
        self.st_dots = self._make_status_lbl(f"Goods Dots: {len(self.config.goods_dots)}", theme.TEXT_SECONDARY)
        self.st_toast = self._make_status_lbl("Ready", theme.TEXT_MUTED)
        self.st_json = self._make_status_lbl(
            f"JSON Synced • {self._preset_paths[self._active_brand].name}", theme.ACCENT_EMERALD
        )

        sb_lay.addWidget(self.st_gpu)
        sb_lay.addWidget(self.st_fps)
        sb_lay.addWidget(self.st_src)
        sb_lay.addWidget(self.st_dots)
        sb_lay.addWidget(self.st_toast, stretch=1)
        sb_lay.addWidget(self.st_json)
        v_lay.addWidget(status_bar)

    @staticmethod
    def _make_tab_btn(text: str, checked: bool = False) -> QtWidgets.QPushButton:
        btn = QtWidgets.QPushButton(text)
        btn.setObjectName("TabBtn")
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setFixedHeight(35)
        return btn

    @staticmethod
    def _make_status_lbl(text: str, color_hex: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet(f"color: {color_hex}; font-family: {theme.FONT_MONO}; font-size: 10px;")
        return lbl

    def _connect_shell(self) -> None:
        self.tab_group.idClicked.connect(self.stack.setCurrentIndex)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        self.btn_reset_stats.clicked.connect(self._on_reset_stats)
        self.btn_export.clicked.connect(self._on_export_report)

        self.tab1.config_mutated.connect(self._save_active_config)
        self.tab1.telemetry_updated.connect(self._on_telemetry)
        self.tab1.toast_message.connect(self._set_toast)

    def _on_preset_changed(self, brand: str) -> None:
        if brand not in self._preset_paths:
            return
        self._active_brand = brand
        self.config = load_store_config(self._preset_paths[brand])
        self.engine.update_config(self.config, reset_metrics=True)
        self.tab1.sync_controls_from_config(self.config)
        self.st_dots.setText(f"Goods Dots: {len(self.config.goods_dots)}")
        self.st_json.setText(f"JSON Synced • {self._preset_paths[brand].name}")
        self._set_toast(f"Loaded preset: {self.config.store_name}")

    def _save_active_config(self) -> None:
        path = self._preset_paths[self._active_brand]
        save_store_config(self.engine.config, path)
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.st_dots.setText(f"Goods Dots: {len(self.engine.config.goods_dots)}")
        self.st_json.setText(f"JSON Saved {now_str} • {path.name}")

    def _on_reset_stats(self) -> None:
        self.engine.reset_session()
        self._set_toast("Session attention & pick-up funnel counters reset.")

    def _on_export_report(self) -> None:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = self._active_brand.lower().replace(" ", "_")
        csv_path = EXPORT_DIR / f"f1_report_{slug}_{stamp}.csv"
        png_path = EXPORT_DIR / f"f1_workspace_{slug}_{stamp}.png"

        snap = self.engine._build_analytics_snapshot()
        export_analytics_csv(snap, csv_path)
        pixmap = self.grab()
        pixmap.save(str(png_path), "PNG")
        self._set_toast(f"Exported {csv_path.name} & {png_path.name} -> exports/")

    @QtCore.Slot(float, str, str)
    def _on_telemetry(self, fps: float, dev: str, src: str) -> None:
        self.st_gpu.setText(f"Engine: {dev}")
        self.st_fps.setText(f"FPS: {fps:4.1f}")
        short_src = Path(src).name if ("/" in src or "\\" in src) and not src.startswith(("synthetic://", "rtsp://")) else src
        self.st_src.setText(f"Source: {short_src}")

    def _set_toast(self, msg: str) -> None:
        self.st_toast.setText(msg)

    def closeEvent(self, event) -> None:
        self.worker.stop_worker()
        super().closeEvent(event)
