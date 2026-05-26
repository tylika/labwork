"""Централізована конфігурація логування.

Усі модулі мають отримувати логер через :func:`get_logger`, щоб
зберегти єдиний формат повідомлень і рівень виводу.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

__all__ = ["get_logger", "configure_root"]


_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"
_CONFIGURED: bool = False


def configure_root(level: int = logging.INFO) -> None:
    """Налаштовує кореневий логер один раз на процес."""

    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root = logging.getLogger()
    # Заміняємо існуючі обробники, щоб уникнути дублювання повідомлень.
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Повертає логер із потрібним налаштуванням.

    Parameters
    ----------
    name : Optional[str]
        Ім'я логера (зазвичай — назва модуля).
    """

    if not _CONFIGURED:
        configure_root()
    return logging.getLogger(name if name else "isothetic")
