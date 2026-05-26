"""Counting / bucket sort для забезпечення O(N + K) у sweep-line.

У модулі :mod:`src.core.polygon_intersection` події замітаючої прямої
впорядковуються виключно через ці утиліти. Категорично заборонено
використовувати ``sorted()``, ``list.sort()``, ``heapq``, ``bisect`` —
саме тому всі сортування винесені у цей окремий модуль, який легко
переглянути на відповідність вимогам лабораторної роботи.

Складність ``counting_sort_by_key`` — O(N + K), де K = ``max_key + 1``.
Для координат екрану K ≤ 960, тож фактично O(N).
"""

from __future__ import annotations

from typing import Callable, List, Sequence, TypeVar

__all__ = [
    "counting_sort_ints",
    "counting_sort_by_key",
    "counting_sort_by_x",
]

T = TypeVar("T")


def counting_sort_ints(values: Sequence[int], max_value: int) -> List[int]:
    """Counting sort для невід'ємних цілих ``values`` ⊂ [0, max_value].

    Алгоритм:
    1. Створити масив лічильників розміру ``max_value + 1``.
    2. Один прохід — увеличити лічильник для кожного значення.
    3. Розгорнути назад у відсортований список.

    Складність: O(N + max_value). Жодних викликів ``sorted()``.
    """

    if max_value < 0:
        return []
    counts = [0] * (max_value + 1)
    for v in values:
        if 0 <= v <= max_value:
            counts[v] += 1
    result: List[int] = []
    for v in range(max_value + 1):
        c = counts[v]
        if c:
            result.extend([v] * c)
    return result


def counting_sort_by_key(
    items: Sequence[T], key: Callable[[T], int], max_key: int
) -> List[T]:
    """Стабільний counting sort елементів за цілим ключем у [0, max_key].

    Використовує бакети-списки розміру ``max_key + 1``. Стабільність
    забезпечена тим, що в межах одного бакету порядок зберігається.

    Складність: O(N + max_key).
    """

    if max_key < 0:
        return []
    buckets: List[List[T]] = [[] for _ in range(max_key + 1)]
    for item in items:
        k = key(item)
        if 0 <= k <= max_key:
            buckets[k].append(item)
    result: List[T] = []
    for bucket in buckets:
        if bucket:
            result.extend(bucket)
    return result


def counting_sort_by_x(events: Sequence, max_coord: int) -> List:
    """Сортує події замітаючої прямої за x-координатою.

    Параметр ``max_coord`` — це ``canvas_width`` (≤ 960 пікселів).
    Складність: O(N + max_coord) ≈ O(N).

    Параметри
    ---------
    events : Sequence
        Будь-які об'єкти з атрибутом ``.x`` (тип int або float).
    max_coord : int
        Максимально можлива x-координата (включно).

    Returns
    -------
    List
        Події у порядку зростання x. У межах однієї x-комірки
        зберігається оригінальний порядок (стабільність).
    """

    return counting_sort_by_key(
        events, key=lambda e: int(round(e.x)), max_key=max_coord
    )
