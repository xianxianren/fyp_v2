"""Application Entry Point — Dual-Perspective Retail Visual Attention & Spatial Analytics (v2)."""

from __future__ import annotations

import sys

from PySide6 import QtCore, QtWidgets

from app.ui.main_window import MainWindow
from app.ui.theme import APP_QSS


def main() -> int:
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Retail Attention & Spatial Analytics v2")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)

    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
