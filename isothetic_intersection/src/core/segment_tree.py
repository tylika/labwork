"""Сегментне дерево з підтримкою лічильника покриттів.

Дерево використовується розширеним алгоритмом sweep-line для підтримки
кількості активних інтервалів у кожній «комірці» по осі Y. Це класична
структура з курсу обчислювальної геометрії (Bentley–Ottmann, Klee).

API
----
* :meth:`SegmentTree.add(lo, hi)` — додає інтервал ``[lo, hi)``.
* :meth:`SegmentTree.remove(lo, hi)` — видаляє раніше доданий інтервал.
* :meth:`SegmentTree.full_coverage_count()` — максимальна глибина
  покриття серед активних комірок.
* :meth:`SegmentTree.covered_segments(y_values)` — повертає список
  ``(y_low, y_high)`` неперервних діапазонів з ненульовим покриттям.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

__all__ = ["SegmentTree"]


@dataclass
class SegmentTree:
    """Сегментне дерево для роботи з відкритими y-інтервалами.

    Parameters
    ----------
    size : int
        Кількість унікальних y-координат після стиснення.
    """

    size: int
    _count: List[int] = field(default_factory=list)
    _max_cover: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Для зручності beremo nearest power of two ≥ size, але дерево
        # реалізоване через індекси 1..(4*size), що працює для будь-якого size.
        n = max(1, self.size)
        self._count = [0] * (4 * n)
        self._max_cover = [0] * (4 * n)

    # ------------------------------------------------------------------
    # Публічні операції
    # ------------------------------------------------------------------

    def add(self, lo: int, hi: int) -> None:
        """Додає інтервал ``[lo, hi)`` (індекси у стиснених координатах)."""

        if lo >= hi:
            return
        self._update(1, 0, max(1, self.size) - 1, lo, hi - 1, +1)

    def remove(self, lo: int, hi: int) -> None:
        """Видаляє раніше доданий інтервал ``[lo, hi)``."""

        if lo >= hi:
            return
        self._update(1, 0, max(1, self.size) - 1, lo, hi - 1, -1)

    def full_coverage_count(self) -> int:
        """Поточна максимальна глибина покриття в дереві."""

        return self._max_cover[1]

    def covered_segments(
        self, y_values: Sequence[float]
    ) -> List[Tuple[float, float]]:
        """Повертає список неперервних відрізків з ненульовим покриттям.

        Parameters
        ----------
        y_values : Sequence[float]
            Відсортований список унікальних y-координат, що відповідає
            індексам комірок дерева.
        """

        segments: List[Tuple[float, float]] = []
        if self.size < 2 or self._max_cover[1] == 0:
            return segments

        start: int | None = None
        # Перебираємо комірки (їх size - 1), визначаємо «активність».
        for i in range(self.size - 1):
            active = self._is_active(i)
            if active and start is None:
                start = i
            elif not active and start is not None:
                segments.append((y_values[start], y_values[i]))
                start = None
        if start is not None:
            segments.append((y_values[start], y_values[self.size - 1]))
        return segments

    # ------------------------------------------------------------------
    # Внутрішня реалізація
    # ------------------------------------------------------------------

    def _update(
        self, node: int, node_lo: int, node_hi: int, lo: int, hi: int, delta: int
    ) -> None:
        if hi < node_lo or node_hi < lo:
            return
        if lo <= node_lo and node_hi <= hi:
            self._count[node] += delta
        else:
            mid = (node_lo + node_hi) // 2
            self._update(2 * node, node_lo, mid, lo, hi, delta)
            self._update(2 * node + 1, mid + 1, node_hi, lo, hi, delta)
        self._pull(node, node_lo, node_hi)

    def _pull(self, node: int, node_lo: int, node_hi: int) -> None:
        if self._count[node] > 0:
            self._max_cover[node] = self._count[node] + self._child_max(
                node, node_lo, node_hi
            )
        else:
            self._max_cover[node] = self._child_max(node, node_lo, node_hi)

    def _child_max(self, node: int, node_lo: int, node_hi: int) -> int:
        if node_lo == node_hi:
            return 0
        return max(self._max_cover[2 * node], self._max_cover[2 * node + 1])

    def _is_active(self, leaf_index: int) -> bool:
        """Чи є комірка з індексом ``leaf_index`` покритою хоча б 1 разом."""

        node = 1
        node_lo, node_hi = 0, max(1, self.size) - 1
        accumulated = 0
        while node_lo < node_hi:
            accumulated += self._count[node]
            mid = (node_lo + node_hi) // 2
            if leaf_index <= mid:
                node = 2 * node
                node_hi = mid
            else:
                node = 2 * node + 1
                node_lo = mid + 1
        accumulated += self._count[node]
        return accumulated > 0
