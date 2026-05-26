"""Колірна схема та QSS-стилі додатку.

Світла тема з акцентом #2196F3 (синій Material) для активних
елементів та #E53935 (червоний Material) для перетину. Прямокутники
малюються напівпрозорими (alpha ≈ 80) кольорами із колеса HSV.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Palette", "MAIN_STYLE"]


@dataclass(frozen=True)
class Palette:
    """Іменована палітра кольорів."""

    background: str = "#FAFAFA"
    panel: str = "#FFFFFF"
    text: str = "#212121"
    text_muted: str = "#616161"
    accent: str = "#2196F3"
    accent_pressed: str = "#1976D2"
    intersection: str = "#E53935"
    grid: str = "#E0E0E0"
    border: str = "#BDBDBD"


PALETTE = Palette()


MAIN_STYLE = f"""
QMainWindow {{
    background-color: {PALETTE.background};
    color: {PALETTE.text};
}}

QWidget#ControlPanel {{
    background-color: {PALETTE.panel};
    border-left: 1px solid {PALETTE.border};
    padding: 12px;
}}

QLabel {{
    color: {PALETTE.text};
    font-size: 13px;
}}

QLabel#SectionTitle {{
    color: {PALETTE.text};
    font-size: 14px;
    font-weight: bold;
    padding-top: 6px;
    padding-bottom: 2px;
}}

QLabel#StatHeader {{
    color: {PALETTE.text_muted};
    font-size: 11px;
    text-transform: uppercase;
}}

QLabel#StatValue {{
    color: {PALETTE.text};
    font-size: 14px;
    font-weight: bold;
}}

QPushButton {{
    background-color: {PALETTE.accent};
    color: white;
    border: none;
    border-radius: 4px;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {PALETTE.accent_pressed};
}}

QPushButton:disabled {{
    background-color: #B0BEC5;
    color: #ECEFF1;
}}

QPushButton#ClearButton {{
    background-color: #FFFFFF;
    color: {PALETTE.text};
    border: 1px solid {PALETTE.border};
}}

QPushButton#ClearButton:hover {{
    background-color: #ECEFF1;
}}

QPushButton#BenchmarkButton {{
    background-color: #455A64;
    color: white;
}}

QPushButton#BenchmarkButton:hover {{
    background-color: #37474F;
}}

QRadioButton, QCheckBox {{
    color: {PALETTE.text};
    font-size: 13px;
    spacing: 6px;
}}

QSpinBox {{
    background-color: {PALETTE.panel};
    color: {PALETTE.text};
    border: 1px solid {PALETTE.border};
    border-radius: 4px;
    padding: 4px 6px;
    font-size: 13px;
}}

QGroupBox {{
    color: {PALETTE.text};
    font-weight: bold;
    border: 1px solid {PALETTE.border};
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 14px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 6px;
}}

QStatusBar {{
    background-color: {PALETTE.panel};
    color: {PALETTE.text};
    border-top: 1px solid {PALETTE.border};
    font-size: 12px;
}}
"""
