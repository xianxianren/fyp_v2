"""Strict Flat Minimalist Theme & Semantic Color Tokens (Zero Shadows, Zero Gradients)."""

from __future__ import annotations

# Surface Elevation Tokens
BG_BASE = "#0F1115"
BG_PANEL = "#161920"
BG_CARD = "#1E222B"
BG_HOVER = "#262B36"
BORDER_HAIRLINE = "#2A2E37"

# Typography Colors
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

# Semantic Telemetry Accents
ACCENT_CYAN = "#06B6D4"      # Gaze cone / Focus mode / Active tab
ACCENT_EMERALD = "#10B981"   # Confirmed 100% ring / Pick-Ups / Star Performer
ACCENT_AMBER = "#F59E0B"     # Charging ring (1-99%) / Warnings
ACCENT_CORAL = "#EF4444"     # Put-Back hesitation / Empty slot alert
ACCENT_SLATE = "#64748B"     # Excluded staff / Occluded dots

FONT_SANS = '"Inter", "Segoe UI", sans-serif'
FONT_MONO = '"JetBrains Mono", "Cascadia Mono", "Consolas", monospace'


APP_QSS = f"""
QMainWindow, QWidget {{
    background-color: {BG_BASE};
    color: {TEXT_PRIMARY};
    font-family: {FONT_SANS};
    font-size: 12px;
}}

QFrame#TopBar {{
    background-color: {BG_PANEL};
    border-bottom: 1px solid {BORDER_HAIRLINE};
}}

QFrame#StatusBar {{
    background-color: {BG_PANEL};
    border-top: 1px solid {BORDER_HAIRLINE};
}}

QFrame#SidePanel {{
    background-color: {BG_PANEL};
    border-left: 1px solid {BORDER_HAIRLINE};
}}

QFrame#TransportBar {{
    background-color: {BG_PANEL};
    border-top: 1px solid {BORDER_HAIRLINE};
}}

QFrame#FlatCard {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 2px;
}}

QFrame#KpiTile {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 2px;
}}

QPushButton {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 2px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {BG_HOVER};
    border-color: #3B4252;
}}

QPushButton:checked, QPushButton#PrimaryBtn {{
    background-color: #102A33;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}

QPushButton#TabBtn {{
    background-color: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 0px 12px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#TabBtn:hover {{
    color: {TEXT_PRIMARY};
    background-color: #1A1E27;
}}

QPushButton#TabBtn:checked {{
    color: {ACCENT_CYAN};
    border-bottom: 2px solid {ACCENT_CYAN};
    background-color: {BG_CARD};
}}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 2px;
    padding: 3px 7px;
    font-size: 11px;
}}

QComboBox:hover, QLineEdit:focus {{
    border-color: {ACCENT_CYAN};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_HAIRLINE};
    selection-background-color: #102A33;
    selection-color: {ACCENT_CYAN};
}}

QTableWidget {{
    background-color: {BG_BASE};
    alternate-background-color: {BG_PANEL};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_HAIRLINE};
    gridline-color: {BORDER_HAIRLINE};
    font-size: 11px;
    selection-background-color: #132A33;
    selection-color: {TEXT_PRIMARY};
}}

QHeaderView::section {{
    background-color: {BG_CARD};
    color: {TEXT_SECONDARY};
    border: none;
    border-right: 1px solid {BORDER_HAIRLINE};
    border-bottom: 1px solid {BORDER_HAIRLINE};
    padding: 4px 6px;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
}}

QSlider::groove:horizontal {{
    border: 1px solid {BORDER_HAIRLINE};
    height: 4px;
    background: {BG_BASE};
}}

QSlider::sub-page:horizontal {{
    background: {ACCENT_CYAN};
    height: 4px;
}}

QSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 1px solid {ACCENT_CYAN};
    width: 10px;
    margin: -4px 0;
    border-radius: 1px;
}}

QSplitter::handle {{
    background-color: {BORDER_HAIRLINE};
}}

QSplitter::handle:horizontal {{
    width: 1px;
}}

QScrollBar:vertical {{
    background: {BG_PANEL};
    width: 8px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background: #2E3440;
    min-height: 20px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QDialog {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_HAIRLINE};
}}
"""
