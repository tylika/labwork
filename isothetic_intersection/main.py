"""Точка входу до додатку «Перетин m ізотетичних многокутників».

Запуск::

    python main.py

При відсутності PyQt6 буде використано PySide6 (див.
:mod:`src.gui.qt_compat`).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Додаємо корінь проєкту до sys.path, щоб імпорти `src.*` працювали
# незалежно від поточної робочої директорії.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.gui.main_window import MainWindow  # noqa: E402
from src.gui.qt_compat import QtWidgets  # noqa: E402
from src.utils.logger import configure_root, get_logger  # noqa: E402


def main() -> int:
    """Запускає GUI-додаток і повертає код виходу."""

    configure_root()
    logger = get_logger("main")
    logger.info("Старт додатку «Перетин m ізотетичних многокутників»")

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
