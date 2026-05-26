"""Контролер ручного вводу прямокутників.

Підписується на сигнал :attr:`CanvasWidget.rectangle_added` і відстежує
кількість доданих прямокутників. Коли користувач досягає ліміту,
полотно перестає приймати нові прямокутники, а викликається callback
для виведення повідомлення.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

from src.core.geometry import IsotheticPolygon, Rectangle

if TYPE_CHECKING:
    from src.gui.canvas_widget import CanvasWidget

__all__ = ["ManualInputController"]


class ManualInputController:
    """Слідкує за кількістю ручних прямокутників і застосовує ліміт."""

    def __init__(
        self,
        canvas: "CanvasWidget",
        limit: int = 100,
        on_limit_reached: Optional[Callable[[], None]] = None,
    ) -> None:
        self._canvas = canvas
        self._limit = limit
        self._counter = 0
        self._on_limit = on_limit_reached
        self._enabled = True
        self._notified = False

        self._canvas.rectangle_added.connect(self._on_rectangle_added)
        self._canvas.polygon_added.connect(self._on_polygon_added)
        self._canvas.canvas_cleared.connect(self.reset_counter)

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        """Вмикає або вимикає прийом нових прямокутників."""

        self._enabled = enabled
        self._canvas.set_manual_mode_enabled(enabled)

    def reset_counter(self) -> None:
        """Скидає лічильник прямокутників (наприклад, після очищення)."""

        self._counter = 0
        self._notified = False
        self._canvas.set_manual_mode_enabled(self._enabled)

    def remaining(self) -> int:
        """Скільки ще прямокутників можна додати."""

        return max(0, self._limit - self._counter)

    # ------------------------------------------------------------------
    # Внутрішнє
    # ------------------------------------------------------------------

    def _on_rectangle_added(self, _rect: Rectangle) -> None:
        self._register_shape()

    def _on_polygon_added(self, _poly: IsotheticPolygon) -> None:
        self._register_shape()

    def _register_shape(self) -> None:
        if not self._enabled:
            return
        self._counter += 1
        if self._counter >= self._limit:
            # Блокуємо подальший прийом.
            self._canvas.set_manual_mode_enabled(False)
            if not self._notified:
                self._notified = True
                if self._on_limit is not None:
                    self._on_limit()
