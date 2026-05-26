"""Сумісність із PyQt6 / PySide6.

Якщо в системі немає PyQt6, проєкт автоматично використовує PySide6.
Імпортувати Qt-символи слід через цей модуль:

>>> from src.gui.qt_compat import QtWidgets, QtCore, QtGui, Signal
"""

from __future__ import annotations

try:  # pragma: no cover — залежить від оточення користувача
    from PyQt6 import QtCore, QtGui, QtWidgets  # type: ignore

    # У PyQt6 «Signal» називається «pyqtSignal».
    Signal = QtCore.pyqtSignal  # type: ignore[attr-defined]
    QT_BINDING = "PyQt6"
except ImportError:  # pragma: no cover — fallback
    from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore

    Signal = QtCore.Signal  # type: ignore[attr-defined]
    QT_BINDING = "PySide6"


__all__ = ["QtCore", "QtGui", "QtWidgets", "Signal", "QT_BINDING"]
