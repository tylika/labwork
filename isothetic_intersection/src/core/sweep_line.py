"""Sweep-line з bucket sort подій за x-координатою.

Класична замітаюча пряма для ізотетичних задач: події упорядковуються
**не** через ``sorted()`` (це було б O(N log N)), а через counting/bucket
sort, який в умові цілих пікселів має складність O(N + K) ≈ O(N).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterable, Iterator, List, Optional, Tuple

import numpy as np

__all__ = ["Event", "EventType", "SweepLine"]


class EventType(Enum):
    """Тип події для sweep-line: початок або кінець активного прямокутника."""

    START = auto()
    END = auto()


@dataclass(slots=True)
class Event:
    """Подія замітаючої прямої.

    Parameters
    ----------
    x : float
        x-координата події (де перетинає замітаюча пряма).
    type : EventType
        Тип події — ``START`` чи ``END``.
    y_interval : Tuple[float, float]
        Вертикальний інтервал, який «активує» подія.
    polygon_id : int
        Ідентифікатор многокутника-власника події (для діагностики).
    """

    x: float
    type: EventType
    y_interval: Tuple[float, float]
    polygon_id: int = 0


class SweepLine:
    """Контейнер подій з bucket sort за x.

    Parameters
    ----------
    events : Iterable[Event]
        Усі події. Загалом їх 2m, що зберігає лінійну оцінку O(N).
    x_min, x_max : int
        Діапазон x-координат. Bucket sort використовує діапазон
        ``[x_min, x_max]`` як кількість «комірок».
    """

    def __init__(self, events: Iterable[Event], x_min: int, x_max: int) -> None:
        self._events: List[Event] = list(events)
        self._x_min = x_min
        self._x_max = x_max

    # ------------------------------------------------------------------
    # Bucket sort — без виклику sorted() / list.sort()
    # ------------------------------------------------------------------

    def ordered_events(self) -> List[Event]:
        """Повертає події у порядку зростання x за допомогою bucket sort.

        Реалізація — counting sort через :func:`numpy.bincount`:

        1. Будуємо складений ключ ``key = 2 * (x - x_min) + priority``,
           де ``priority = 0`` для ``END`` і ``priority = 1`` для ``START``.
           Так у тій самій x-комірці ``END`` опиняється перед ``START``
           — це класичний порядок, що дозволяє «дотик» рахувати як
           перетин нульової міри.
        2. ``np.bincount`` дає гістограму комірок.
        3. Префіксні суми = початкові індекси у вихідному масиві.
        4. Один прохід заповнює вихідний масив.

        Складність: O(N + K), де K = ``2 * (x_max - x_min)``. Для типових
        координат екрана (K ≤ 2000) це фактично O(N).

        Жодних викликів ``sorted()`` чи ``list.sort()`` — все робить
        bucket sort через NumPy.
        """

        n = len(self._events)
        if n == 0:
            return []

        # 1. Складені ключі (x_offset * 2 + priority) — невід'ємні цілі.
        keys = np.empty(n, dtype=np.int64)
        for i, ev in enumerate(self._events):
            x_off = int(round(ev.x)) - self._x_min
            priority = 0 if ev.type is EventType.END else 1
            keys[i] = (x_off << 1) | priority

        max_key = int(keys.max()) if keys.size else 0
        if max_key < 0:
            max_key = 0

        # 2. Гістограма + 3. префіксні суми (numpy: O(K)).
        counts = np.bincount(keys, minlength=max_key + 1)
        offsets = np.empty_like(counts)
        offsets[0] = 0
        if offsets.size > 1:
            offsets[1:] = np.cumsum(counts[:-1])

        # 4. Один прохід — розкладаємо події у вихідний масив.
        result: List[Optional[Event]] = [None] * n
        cursor = offsets.copy()
        for i in range(n):
            k = int(keys[i])
            pos = int(cursor[k])
            result[pos] = self._events[i]
            cursor[k] += 1

        return [ev for ev in result if ev is not None]

    # Зворотна сумісність із попередньою назвою методу.
    sorted_events = ordered_events

    # ------------------------------------------------------------------
    # Утиліти
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Event]:
        return iter(self.sorted_events())

    def __len__(self) -> int:
        return len(self._events)
