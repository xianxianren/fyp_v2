"""Compact Flat Dialogs for Editing Merchandise White Dots, Obstacles, and RTSP Streams."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from app.core.store_schema import ElementTags, GoodsDot


CATEGORIES = ["Beverage", "Snack", "Instant Food", "Canned Food", "Household", "Personal Care", "Chilled"]
VISUAL_CUES = [
    "Bright Red Pack",
    "High-Contrast Yellow",
    "High-Contrast Blue",
    "Signature Green",
    "Minimalist Clear",
    "Multipack Shrink",
]
PLACEMENTS = [
    "Eye-Level",
    "Eye-Level + Promo Tag",
    "Top-Reach",
    "Waist-Level",
    "Waist-Level + Promo Tag",
    "Bottom-Shelf",
]


class GoodsDotDialog(QtWidgets.QDialog):
    """Flat modal editor for adding or modifying a Merchandise White Dot and its tags."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        suggested_tier: str = "Eye-Level",
        existing: GoodsDot | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Goods Dot" if existing else "Add Goods White Dot")
        self.setModal(True)
        self.setMinimumWidth(340)
        self.deleted = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        form = QtWidgets.QFormLayout()
        form.setSpacing(6)

        self.name_edit = QtWidgets.QLineEdit(existing.name if existing else "New Shelf Good")
        self.cat_combo = QtWidgets.QComboBox()
        self.cat_combo.setEditable(True)
        self.cat_combo.addItems(CATEGORIES)
        if existing:
            self.cat_combo.setCurrentText(existing.tags.category)

        self.cue_combo = QtWidgets.QComboBox()
        self.cue_combo.setEditable(True)
        self.cue_combo.addItems(VISUAL_CUES)
        if existing:
            self.cue_combo.setCurrentText(existing.tags.visual_cue)

        self.place_combo = QtWidgets.QComboBox()
        self.place_combo.setEditable(True)
        self.place_combo.addItems(PLACEMENTS)
        self.place_combo.setCurrentText(existing.tags.placement_promo if existing else suggested_tier)

        form.addRow("Merchandise Name:", self.name_edit)
        form.addRow("Category Tag:", self.cat_combo)
        form.addRow("Visual Cue Tag:", self.cue_combo)
        form.addRow("Placement / Promo:", self.place_combo)
        layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        if existing is not None:
            del_btn = QtWidgets.QPushButton("Delete Dot")
            del_btn.setStyleSheet("color: #EF4444; border-color: #EF4444;")
            del_btn.clicked.connect(self._on_delete)
            btn_row.addWidget(del_btn)
        btn_row.addStretch(1)

        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QtWidgets.QPushButton("Save Dot")
        ok_btn.setObjectName("PrimaryBtn")
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def _on_delete(self) -> None:
        self.deleted = True
        self.accept()

    def values(self) -> tuple[str, ElementTags]:
        name = self.name_edit.text().strip() or "Unnamed Item"
        tags = ElementTags(
            category=self.cat_combo.currentText().strip() or "General",
            visual_cue=self.cue_combo.currentText().strip() or "Standard Pack",
            placement_promo=self.place_combo.currentText().strip() or "Eye-Level",
        )
        return (name, tags)


class RtspSourceDialog(QtWidgets.QDialog):
    """Minimal dialog for entering an RTSP camera stream URL."""

    def __init__(self, parent: QtWidgets.QWidget | None, current_url: str = "rtsp://192.168.1.50:554/stream1") -> None:
        super().__init__(parent)
        self.setWindowTitle("Connect RTSP Camera Stream")
        self.setMinimumWidth(380)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        lbl = QtWidgets.QLabel("Enter RTSP / HTTP stream URL:")
        self.url_edit = QtWidgets.QLineEdit(current_url)
        layout.addWidget(lbl)
        layout.addWidget(self.url_edit)

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        connect = QtWidgets.QPushButton("Connect")
        connect.setObjectName("PrimaryBtn")
        connect.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(connect)
        layout.addLayout(row)

    def stream_url(self) -> str:
        return self.url_edit.text().strip()
