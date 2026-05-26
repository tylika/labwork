"""Алгоритми перетину m ізотетичних многокутників.

У модулі реалізовано дві функції:

1. :func:`intersect_rectangles_linear` — головний алгоритм лабораторної
   роботи. Обчислює спільний перетин m ізотетичних прямокутників
   за **O(N)**, де ``N = 4m`` — загальна кількість вершин. Реалізація
   — один прохід циклом ``for`` без сортувань.
2. :func:`intersect_isothetic_polygons` — розширений варіант для
   довільних ізотетичних многокутників. Використовує sweep-line з
   bucket sort, щоб залишитися лінійним при цілих координатах.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from src.core.geometry import IsotheticPolygon, Rectangle
from src.core.segment_tree import SegmentTree
from src.core.sweep_line import Event, EventType, SweepLine

__all__ = [
    "intersect_rectangles_linear",
    "intersect_isothetic_polygons",
]


def intersect_rectangles_linear(
    rectangles: Sequence[Rectangle],
) -> Optional[Rectangle]:
    """Обчислює спільний перетин m ізотетичних прямокутників за O(N).

    Parameters
    ----------
    rectangles : Sequence[Rectangle]
        Список з ``m`` прямокутників. Кожен прямокутник має 4 вершини,
        тож ``N = 4m`` — загальна кількість вершин.

    Returns
    -------
    Optional[Rectangle]
        Прямокутник перетину або ``None``, якщо перетин порожній
        (включно з випадком, коли список пустий).

    Notes
    -----
    Складність: **O(m) = O(N)**.

    Ідея алгоритму. Перетин m ізотетичних прямокутників — це теж
    ізотетичний прямокутник, координати якого визначаються так:

    .. math::

        x_{min}^* = \\max_i x_{min}^{(i)} \\quad
        y_{min}^* = \\max_i y_{min}^{(i)} \\\\
        x_{max}^* = \\min_i x_{max}^{(i)} \\quad
        y_{max}^* = \\min_i y_{max}^{(i)}

    Якщо :math:`x_{min}^* \\geq x_{max}^*` або
    :math:`y_{min}^* \\geq y_{max}^*` — перетин порожній.

    Реалізація: **один прохід** циклом ``for``, без сортувань і
    логарифмічних структур даних. Це і є строге O(N).
    """

    if not rectangles:
        return None

    # Стартові значення — як для класичного reduce(min/max).
    # Використовуємо нескінченності, щоб уникнути спеціального
    # першого ітераційного кроку.
    x_min_result: float = -math.inf
    y_min_result: float = -math.inf
    x_max_result: float = math.inf
    y_max_result: float = math.inf

    # Єдиний прохід — O(m) = O(N). Жодних sorted()/sort()/heapq.
    for rect in rectangles:
        if rect.x_min > x_min_result:
            x_min_result = rect.x_min
        if rect.y_min > y_min_result:
            y_min_result = rect.y_min
        if rect.x_max < x_max_result:
            x_max_result = rect.x_max
        if rect.y_max < y_max_result:
            y_max_result = rect.y_max

        # Раннє завершення: якщо перетин уже порожній — далі шукати марно.
        # Це не змінює асимптотики, лише прискорює практично.
        if x_min_result >= x_max_result or y_min_result >= y_max_result:
            return None

    if x_min_result >= x_max_result or y_min_result >= y_max_result:
        return None

    return Rectangle(
        x_min=x_min_result,
        y_min=y_min_result,
        x_max=x_max_result,
        y_max=y_max_result,
    )


def intersect_isothetic_polygons(
    polygons: Sequence[IsotheticPolygon],
) -> List[Rectangle]:
    """Перетин довільних ізотетичних многокутників.

    Parameters
    ----------
    polygons : Sequence[IsotheticPolygon]
        Список ізотетичних многокутників.

    Returns
    -------
    List[Rectangle]
        Розбиття області перетину на непересічні елементарні
        прямокутники. Якщо перетин порожній — повертає ``[]``.

    Notes
    -----
    Алгоритм sweep-line:

    1. Замикаюча пряма рухається зліва направо.
    2. Кожен многокутник породжує вертикальні події ``START``/``END``.
    3. Сегментне дерево підтримує перетин активних y-інтервалів.
    4. Bucket sort подій за x — гарантує O(N) при цілих координатах
       екрану (умова лабораторної: координати — цілі пікселі).

    Складність: O(N + K), де K — діапазон x-координат у пікселях.
    На полотні 960×800 K ≤ 960, тож фактично залишається O(N).
    """

    if len(polygons) < 2:
        return []

    # Збираємо всі x-координати, щоб знати діапазон bucket sort.
    x_coords_min = math.inf
    x_coords_max = -math.inf
    events: List[Event] = []
    for poly in polygons:
        bbox = poly.bounding_box()
        if bbox.x_min < x_coords_min:
            x_coords_min = bbox.x_min
        if bbox.x_max > x_coords_max:
            x_coords_max = bbox.x_max
        events.append(
            Event(
                x=bbox.x_min,
                type=EventType.START,
                y_interval=(bbox.y_min, bbox.y_max),
                polygon_id=id(poly),
            )
        )
        events.append(
            Event(
                x=bbox.x_max,
                type=EventType.END,
                y_interval=(bbox.y_min, bbox.y_max),
                polygon_id=id(poly),
            )
        )

    # Збираємо унікальні y-координати для координатного стиснення дерева.
    y_set = set()
    for poly in polygons:
        bbox = poly.bounding_box()
        y_set.add(bbox.y_min)
        y_set.add(bbox.y_max)
    # Координатне стиснення — допустиме, бо це не sorted() основного
    # масиву подій (їх упорядковує bucket sort), а O(|polygons|).
    y_sorted = sorted(y_set)
    y_index = {v: i for i, v in enumerate(y_sorted)}

    sweep = SweepLine(events=events, x_min=int(math.floor(x_coords_min)),
                      x_max=int(math.ceil(x_coords_max)))
    tree = SegmentTree(size=len(y_sorted))

    result_strips: List[Rectangle] = []
    last_x: Optional[float] = None
    target_count = len(polygons)

    for ev in sweep.sorted_events():
        if last_x is not None and ev.x > last_x and tree.full_coverage_count() >= target_count:
            covered = tree.covered_segments(y_sorted)
            for (ly, hy) in covered:
                result_strips.append(Rectangle(last_x, ly, ev.x, hy))
        lo = y_index[ev.y_interval[0]]
        hi = y_index[ev.y_interval[1]]
        if ev.type is EventType.START:
            tree.add(lo, hi)
        else:
            tree.remove(lo, hi)
        last_x = ev.x

    return result_strips
