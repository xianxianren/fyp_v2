"""Flat Architectural 'Coming Soon' Views for Function 2 (Ceiling Heatmap) & Function 3 (2D Twin)."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from app.ui import theme


class ComingSoonTabView(QtWidgets.QWidget):
    """Minimalist flat placeholder view matching the #0F1115 / #161920 / #1E222B workspace language."""

    def __init__(
        self,
        module_badge: str,
        title: str,
        subtitle: str,
        planned_specs: list[str],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(1)

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)

        card = QtWidgets.QFrame()
        card.setObjectName("FlatCard")
        card.setFixedWidth(560)
        c_lay = QtWidgets.QVBoxLayout(card)
        c_lay.setContentsMargins(20, 18, 20, 18)
        c_lay.setSpacing(10)

        badge = QtWidgets.QLabel(f"{module_badge}  •  COMING SOON")
        badge.setStyleSheet(
            f"color: {theme.ACCENT_AMBER}; font-family: {theme.FONT_MONO}; font-size: 11px; font-weight: 700;"
        )

        h_lbl = QtWidgets.QLabel(title)
        h_lbl.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 16px; font-weight: 700;")
        h_lbl.setWordWrap(True)

        sub_lbl = QtWidgets.QLabel(subtitle)
        sub_lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 12px;")
        sub_lbl.setWordWrap(True)

        sep = QtWidgets.QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background-color: {theme.BORDER_HAIRLINE};")

        spec_hdr = QtWidgets.QLabel("RESERVED ARCHITECTURAL HOOKS (READY IN store_schema.py):")
        spec_hdr.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 10px; font-weight: 700;")

        c_lay.addWidget(badge)
        c_lay.addWidget(h_lbl)
        c_lay.addWidget(sub_lbl)
        c_lay.addWidget(sep)
        c_lay.addWidget(spec_hdr)

        for item in planned_specs:
            bullet = QtWidgets.QLabel(f"•  {item}")
            bullet.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 11px;")
            bullet.setWordWrap(True)
            c_lay.addWidget(bullet)

        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)


def create_tab2_placeholder() -> ComingSoonTabView:
    return ComingSoonTabView(
        module_badge="FUNCTION 2 — SECONDARY AI",
        title="Overhead Spatial Heatmap & Shelving Stay",
        subtitle="Reserved workspace for wide-angle ceiling CCTV foot-traffic density heatmaps and shelving unit stay duration tracking.",
        planned_specs=[
            "Custom MOT20 YOLO (weights/f2_overhead_best.pt) + BoT-SORT overhead crowd tracker",
            "Per-shelf overhead ROI polygon telemetry (`ShelfUnit.f2_overhead_roi` already bound in JSON)",
            "Macro KPI Strip: Current Footfall, Unique Visitors, Busiest Shelving Unit, Avg Store Stay (s)",
            "Dataset staging directory ready at datasets/f2_mot20_overhead/",
        ],
    )


def create_tab3_placeholder() -> ComingSoonTabView:
    return ComingSoonTabView(
        module_badge="FUNCTION 3 — MANAGEMENT HUB",
        title="2D Store Floorplan, Uniform & CCTV Digital Twin",
        subtitle="Reserved interactive QGraphicsView CAD floorplan builder for multi-shelf layout design, camera pinning, and store-wide heat overlays.",
        planned_specs=[
            "2D fixture coordinates (`ShelfUnit.floorplan_rect`) & Camera bindings (`CameraBinding`) active in store_schema.py",
            "Direct launch bridge from pinned CCTV cameras into Tab 1 (Shelf Gaze) and Tab 2 (Ceiling Heatmap)",
            "Unified Store Performance Overlay combining Floor Dwell + Function 1 AES scores",
            "Note: Staff Uniform enrollment & Goods Dot tagging are already usable directly inside Tab 1 right now",
        ],
    )
