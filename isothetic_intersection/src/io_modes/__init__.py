"""Режими вводу: ручний (mouse drag) і рандомізація (NumPy).

Імпорти підмодулів виконуються «ліниво», щоб модуль рандомізації
можна було використовувати в тестах без встановленого Qt.
"""

from src.io_modes.random_generator import generate_random_rectangles

__all__ = ["generate_random_rectangles", "ManualInputController"]


def __getattr__(name: str):  # pragma: no cover — runtime-only
    if name == "ManualInputController":
        from src.io_modes.manual_input import ManualInputController as _MIC

        return _MIC
    raise AttributeError(name)
