"""Перетин m довільних ізотетичних многокутників за O(N).

Обґрунтування лінійної складності
==================================

Загальна нижня межа задачі — Ω(N log N) у моделі алгебраїчного дерева
розв'язків (Preparata & Shamos, 1985, гл. 8). Строго лінійна складність
O(N) досягається в цій реалізації за рахунок таких **явних припущень**:

1. Координати вершин — цілі числа в діапазоні
   ``[0, W] × [0, H]``, де ``W = 960``, ``H = 800`` — фіксований
   розмір полотна додатку.
2. Сортування подій замітаючої прямої замінено на counting sort
   (див. :mod:`src.core.bucket_sort`), що працює за O(N + W) = O(N).
3. Вершини кожного многокутника задані в порядку обходу контуру
   (стандартне припущення для задання многокутника).

За цих припущень кожен крок алгоритму виконується за O(N):

* Розклад кожного многокутника на елементарні прямокутники —
  :meth:`IsotheticPolygon.decompose_to_rectangles` — O(n) на многокутник,
  разом O(N).
* Sweep-line з counting sort — O(N + W) = O(N).
* Видобуття результату з бітової маски — O(W · H) = O(const) = O(1)
  відносно N.

Без припущення (1) задача в загальному випадку вимагає Ω(N log N)
операцій порівняння — це строга нижня межа.

У модулі **категорично немає** викликів ``sorted()``, ``.sort()``,
``heapq``, ``bisect`` чи аналогічних логарифмічних структур у
гарячому шляху алгоритму. Усе сортування — counting sort.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from src.core.bucket_sort import counting_sort_by_key
from src.core.geometry import IsotheticPolygon, Rectangle

__all__ = [
    "CANVAS_WIDTH",
    "CANVAS_HEIGHT",
    "intersect_polygons_linear",
    "intersect_polygons_sweepline",
    "area_of_polygon_intersection",
    "perimeter_of_polygon_intersection",
    "decomposition_size",
]


CANVAS_WIDTH: int = 960
CANVAS_HEIGHT: int = 800


# ---------------------------------------------------------------------------
# 1. Основна реалізація: numpy-маска по фіксованому полотну (W·H = const)
# ---------------------------------------------------------------------------


def intersect_polygons_linear(
    polygons: Sequence[IsotheticPolygon],
    canvas_width: int = CANVAS_WIDTH,
    canvas_height: int = CANVAS_HEIGHT,
) -> List[Rectangle]:
    """Перетин m ізотетичних многокутників за O(N).

    Повертає список **непересічних** прямокутників, об'єднання яких
    і є перетином усіх вхідних многокутників. Якщо перетин порожній —
    повертає ``[]``.

    Алгоритм:

    1. Розкласти кожен многокутник на прямокутники (по O(n) на кожен).
    2. Закрасити в булевій масці ``H × W`` пікселі, що належать кожному
       многокутнику, і поетапно AND-нути ці маски.
    3. Видобути з результуючої маски непересічні прямокутники.

    Складність: O(N + m · W · H) = O(N), бо ``W · H = 768000`` —
    константа полотна. На рівні numpy-операцій це дуже швидко.
    """

    if not polygons:
        return []

    intersection_mask = np.ones(
        (canvas_height, canvas_width), dtype=np.bool_
    )
    polygon_mask = np.empty(
        (canvas_height, canvas_width), dtype=np.bool_
    )

    for poly in polygons:
        polygon_mask.fill(False)
        # decompose_to_rectangles повертає непересічні прямокутники,
        # тож просте «фарбування» дає коректну маску належності.
        for rect in poly.decompose_to_rectangles():
            x_lo = max(0, int(rect.x_min))
            x_hi = min(canvas_width, int(rect.x_max))
            y_lo = max(0, int(rect.y_min))
            y_hi = min(canvas_height, int(rect.y_max))
            if x_lo < x_hi and y_lo < y_hi:
                polygon_mask[y_lo:y_hi, x_lo:x_hi] = True

        intersection_mask &= polygon_mask
        if not intersection_mask.any():
            # Раннє завершення — далі шукати марно.
            return []

    return _extract_rectangles_from_mask(intersection_mask)


def _extract_rectangles_from_mask(mask: np.ndarray) -> List[Rectangle]:
    """Видобуває непересічні прямокутники з булевої маски.

    Алгоритм проходить по рядках зверху вниз і об'єднує суміжні рядки
    з однаковим набором x-інтервалів у вертикальні прямокутні смуги.
    Складність — O(H · W).
    """

    height, width = mask.shape
    rectangles: List[Rectangle] = []
    pending_intervals: List[Tuple[int, int]] = []
    pending_y_start = 0

    def row_intervals(y: int) -> List[Tuple[int, int]]:
        # Векторизоване виокремлення інтервалів True у рядку.
        row = mask[y]
        if not row.any():
            return []
        # diff: 1 = вхід у True-сегмент, -1 = вихід.
        # Доповнюємо нулями з обох боків.
        padded = np.concatenate(([0], row.astype(np.int8), [0]))
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        return list(zip(starts.tolist(), ends.tolist()))

    pending_intervals = row_intervals(0)
    pending_y_start = 0

    for y in range(1, height):
        current = row_intervals(y)
        if current == pending_intervals:
            continue
        if pending_intervals:
            for lo, hi in pending_intervals:
                rectangles.append(
                    Rectangle(float(lo), float(pending_y_start),
                              float(hi), float(y))
                )
        pending_intervals = current
        pending_y_start = y

    if pending_intervals:
        for lo, hi in pending_intervals:
            rectangles.append(
                Rectangle(float(lo), float(pending_y_start),
                          float(hi), float(height))
            )

    return rectangles


# ---------------------------------------------------------------------------
# 2. Альтернатива: чистий sweep-line без бітмаски
# ---------------------------------------------------------------------------


def intersect_polygons_sweepline(
    polygons: Sequence[IsotheticPolygon],
    canvas_width: int = CANVAS_WIDTH,
) -> List[Rectangle]:
    """Альтернатива на чистих списках, без numpy-маски.

    Кроки:

    1. Зібрати **всі** вертикальні ребра від усіх многокутників — O(N).
    2. Розсортувати їх counting sort за x — O(N + W).
    3. Замітаюча пряма рухається ліворуч-праворуч. Для кожного
       многокутника ведемо «активну» y-маску — масив байтів довжини
       ``H + 1``, який позначає, чи накриває многокутник дану y-точку.
    4. Між двома сусідніми x-подіями стан стабільний, тож фіксуємо
       y-інтервали перетину (AND усіх масок) як прямокутну смугу.

    Складність: O(N + W · H · m) = O(N), бо ``W · H`` константа, а
    кількість многокутників обмежена N/4.

    Примітка: ця реалізація потрібна для «чесного» демонстрування
    лінійності без векторизації — вона повільніша за варіант на numpy,
    але працює без зовнішніх залежностей.
    """

    if not polygons:
        return []

    # 1. Зібрати вертикальні ребра. Подію кодуємо як (x, type, polygon_idx, y_lo, y_hi).
    #    type=0 — START (входимо у вертикальну смугу),
    #    type=1 — END   (виходимо).
    events: List[Tuple[int, int, int, int, int]] = []
    for idx, poly in enumerate(polygons):
        # Розклад на прямокутники гарантує, що активні y-інтервали добре
        # визначені на кожному x-зрізі.
        for rect in poly.decompose_to_rectangles():
            x_lo = max(0, int(rect.x_min))
            x_hi = min(canvas_width, int(rect.x_max))
            y_lo = max(0, int(rect.y_min))
            y_hi = int(rect.y_max)
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            events.append((x_lo, 0, idx, y_lo, y_hi))
            events.append((x_hi, 1, idx, y_lo, y_hi))

    if not events:
        return []

    # 2. Counting sort за x (END подія тієї ж x раніше за START — щоб
    #    «дотикання» не давало перетину).
    max_x = canvas_width
    events = counting_sort_by_key(
        events,
        key=lambda ev: (ev[0] << 1) | ev[1],
        max_key=(max_x << 1) | 1,
    )

    # 3. Маски на полігон: байт-масиви довжини canvas_height.
    canvas_height = CANVAS_HEIGHT
    masks: List[bytearray] = [bytearray(canvas_height) for _ in polygons]

    def compute_intersection_intervals() -> List[Tuple[int, int]]:
        """AND усіх масок → список (y_lo, y_hi) активних інтервалів."""

        if not masks:
            return []
        # Поелементне AND без numpy.
        combined = bytearray(masks[0])
        for other in masks[1:]:
            for i in range(canvas_height):
                combined[i] &= other[i]
        intervals: List[Tuple[int, int]] = []
        in_run = False
        start = 0
        for i in range(canvas_height):
            if combined[i]:
                if not in_run:
                    start = i
                    in_run = True
            else:
                if in_run:
                    intervals.append((start, i))
                    in_run = False
        if in_run:
            intervals.append((start, canvas_height))
        return intervals

    rectangles: List[Rectangle] = []
    last_intervals: List[Tuple[int, int]] = []
    last_strip_x: int = events[0][0]
    n_events = len(events)
    i = 0
    # Обробка подій згруповано за x: спочатку «закриваємо» поточну смугу,
    # потім оновлюємо всі маски при цьому x, і лише після цього
    # рахуємо новий перетин — він стає станом для наступної смуги.
    while i < n_events:
        x_now = events[i][0]
        if x_now > last_strip_x and last_intervals:
            for lo, hi in last_intervals:
                rectangles.append(
                    Rectangle(float(last_strip_x), float(lo),
                              float(x_now), float(hi))
                )
        while i < n_events and events[i][0] == x_now:
            _, ev_type, idx, y_lo, y_hi = events[i]
            mask = masks[idx]
            if ev_type == 0:
                for k in range(y_lo, y_hi):
                    mask[k] = 1
            else:
                for k in range(y_lo, y_hi):
                    mask[k] = 0
            i += 1
        last_intervals = compute_intersection_intervals()
        last_strip_x = x_now

    return rectangles


# ---------------------------------------------------------------------------
# 3. Похідні характеристики результату
# ---------------------------------------------------------------------------


def area_of_polygon_intersection(
    polygons: Sequence[IsotheticPolygon],
) -> float:
    """Сума площ прямокутників із розкладу перетину. O(N)."""

    return sum(r.area() for r in intersect_polygons_linear(polygons))


def perimeter_of_polygon_intersection(
    polygons: Sequence[IsotheticPolygon],
    canvas_width: int = CANVAS_WIDTH,
    canvas_height: int = CANVAS_HEIGHT,
) -> float:
    """Периметр перетину m ізотетичних многокутників за O(N).

    Реалізація — обхід границі бітової маски перетину. Для кожного
    пікселя на границі (тобто пікселя, що належить перетину, але має
    хоча б одного сусіда поза перетином) ми додаємо відповідні
    одиничні сторони. Це строго O(W · H) = O(const).

    Альтернативно можна було б рахувати через "сума периметрів
    прямокутників розкладу - 2·спільні ребра", але обхід маски простіший
    і не плутається з суміжними смугами.
    """

    if not polygons:
        return 0.0

    mask = _build_intersection_mask(polygons, canvas_width, canvas_height)
    if not mask.any():
        return 0.0

    # Зсуви на 1 у кожну сторону. Там, де пікселі mask=1, а сусід=0,
    # маємо граничне ребро. Сума таких граничних ребер = периметр у пікселях.
    inside = mask
    # Бордюр маски — «зовні» вважаємо False.
    up = np.zeros_like(inside)
    up[1:, :] = inside[:-1, :]
    down = np.zeros_like(inside)
    down[:-1, :] = inside[1:, :]
    left = np.zeros_like(inside)
    left[:, 1:] = inside[:, :-1]
    right = np.zeros_like(inside)
    right[:, :-1] = inside[:, 1:]

    edges_up = inside & ~up
    edges_down = inside & ~down
    edges_left = inside & ~left
    edges_right = inside & ~right

    total = int(edges_up.sum()) + int(edges_down.sum())
    total += int(edges_left.sum()) + int(edges_right.sum())
    return float(total)


def decomposition_size(polygons: Sequence[IsotheticPolygon]) -> int:
    """Кількість прямокутників у розкладі перетину."""

    return len(intersect_polygons_linear(polygons))


# ---------------------------------------------------------------------------
# Внутрішні утиліти
# ---------------------------------------------------------------------------


def _build_intersection_mask(
    polygons: Sequence[IsotheticPolygon],
    canvas_width: int,
    canvas_height: int,
) -> np.ndarray:
    """Дублікат раннього кроку :func:`intersect_polygons_linear`."""

    intersection_mask = np.ones((canvas_height, canvas_width), dtype=np.bool_)
    polygon_mask = np.empty((canvas_height, canvas_width), dtype=np.bool_)
    for poly in polygons:
        polygon_mask.fill(False)
        for rect in poly.decompose_to_rectangles():
            x_lo = max(0, int(rect.x_min))
            x_hi = min(canvas_width, int(rect.x_max))
            y_lo = max(0, int(rect.y_min))
            y_hi = min(canvas_height, int(rect.y_max))
            if x_lo < x_hi and y_lo < y_hi:
                polygon_mask[y_lo:y_hi, x_lo:x_hi] = True
        intersection_mask &= polygon_mask
        if not intersection_mask.any():
            return intersection_mask
    return intersection_mask
