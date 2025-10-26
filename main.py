from __future__ import annotations
from PyQt6 import QtWidgets
from pathlib import Path
from ui.window import MainWindow
from core.config import AppConfig


def main():
    app = QtWidgets.QApplication([])
    root = Path(__file__).resolve().parent
    cfg = AppConfig(root)
    cfg.load()
    win = MainWindow(root)
    win.show()
    app.exec()


if __name__ == '__main__':
    main()
