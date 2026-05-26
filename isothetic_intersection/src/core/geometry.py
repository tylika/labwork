"""Геометричні примітиви для ізотетичних обчислень.

Модуль містить базові типи даних:

* :class:`Point` — точка на площині (x, y).
* :class:`Rectangle` — ізотетичний (з осями паралельно координатним) прямокутник.
* :class:`IsotheticPolygon` — багатокутник, усі ребра якого паралельні осям.

Усі операції над прямокутниками реалізовані «вручну», без зовнішніх
геометричних бібліотек, відповідно до постановки лабораторної роботи.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Point",
    "Rectangle",
    "IsotheticPolygon",
    "make_l_shape",
    "make_u_shape",
    "make_t_shape",
    "make_cross_shape",
    "make_staircase_shape",
    "make_double_notch_shape",
]


# Епсилон для порівнянь з плаваючою комою у крайових випадках.
_EPS: float = 1e-9


@dataclass(frozen=True, slots=True)
class Point:
    """Точка на координатній площині.

    Parameters
    ----------
    x : float
        Координата по осі OX.
    y : float
        Координата по осі OY.
    """

    x: float
    y: float

    def as_tuple(self) -> Tuple[float, float]:
        """Повертає (x, y) як кортеж — зручно для NumPy / Qt."""

        return self.x, self.y


@dataclass(frozen=True, slots=True)
class Rectangle:
    """Ізотетичний прямокутник, заданий двома діагональними точками.

    Інваріант: ``x_min <= x_max`` і ``y_min <= y_max``. Конструктор не
    перевпорядковує координати автоматично — це робиться у фабриці
    :meth:`from_corners`, оскільки геометричні алгоритми (наприклад,
    однопрохідний перетин) розраховують на коректний інваріант.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    # --- Фабрики ---------------------------------------------------------

    @staticmethod
    def from_corners(x1: float, y1: float, x2: float, y2: float) -> "Rectangle":
        """Створює прямокутник із двох довільних діагональних точок.

        Координати автоматично впорядковуються, тож можна передавати
        точки кліку та відпускання миші у будь-якому порядку.
        """

        return Rectangle(
            x_min=min(x1, x2),
            y_min=min(y1, y2),
            x_max=max(x1, x2),
            y_max=max(y1, y2),
        )

    @staticmethod
    def from_points(p1: Point, p2: Point) -> "Rectangle":
        """Створює прямокутник із двох об'єктів :class:`Point`."""

        return Rectangle.from_corners(p1.x, p1.y, p2.x, p2.y)

    # --- Основні операції -----------------------------------------------

    def width(self) -> float:
        """Ширина прямокутника по осі X."""

        return self.x_max - self.x_min

    def height(self) -> float:
        """Висота прямокутника по осі Y."""

        return self.y_max - self.y_min

    def area(self) -> float:
        """Площа прямокутника. Для порожнього повертає 0."""

        if self.is_empty():
            return 0.0
        return self.width() * self.height()

    def is_empty(self) -> bool:
        """Чи є прямокутник «виродженим» (нульова або від'ємна площа)."""

        return self.x_min >= self.x_max - _EPS or self.y_min >= self.y_max - _EPS

    def contains_point(self, p: Point) -> bool:
        """Чи лежить точка всередині прямокутника (включно з межею)."""

        return (
            self.x_min - _EPS <= p.x <= self.x_max + _EPS
            and self.y_min - _EPS <= p.y <= self.y_max + _EPS
        )

    def intersects(self, other: "Rectangle") -> bool:
        """Чи має поточний прямокутник непорожній перетин з ``other``.

        Returns
        -------
        bool
            ``True`` якщо існує точка, спільна для обох прямокутників
            із ненульовою сумарною мірою (області перетинаються).
        """

        return not (
            self.x_max <= other.x_min
            or other.x_max <= self.x_min
            or self.y_max <= other.y_min
            or other.y_max <= self.y_min
        )

    def intersection(self, other: "Rectangle") -> Optional["Rectangle"]:
        """Перетин двох прямокутників.

        Returns
        -------
        Optional[Rectangle]
            Прямокутник перетину або ``None``, якщо перетин порожній.
        """

        x_min = max(self.x_min, other.x_min)
        y_min = max(self.y_min, other.y_min)
        x_max = min(self.x_max, other.x_max)
        y_max = min(self.y_max, other.y_max)
        if x_min >= x_max or y_min >= y_max:
            return None
        return Rectangle(x_min, y_min, x_max, y_max)

    def union_bbox(self, other: "Rectangle") -> "Rectangle":
        """Мінімальний охоплюючий прямокутник для пари."""

        return Rectangle(
            x_min=min(self.x_min, other.x_min),
            y_min=min(self.y_min, other.y_min),
            x_max=max(self.x_max, other.x_max),
            y_max=max(self.y_max, other.y_max),
        )

    # --- Утиліти --------------------------------------------------------

    def vertices(self) -> Tuple[Point, Point, Point, Point]:
        """Чотири вершини у порядку (lb, rb, rt, lt)."""

        return (
            Point(self.x_min, self.y_min),
            Point(self.x_max, self.y_min),
            Point(self.x_max, self.y_max),
            Point(self.x_min, self.y_max),
        )

    def __iter__(self):
        yield self.x_min
        yield self.y_min
        yield self.x_max
        yield self.y_max


@dataclass(slots=True)
class IsotheticPolygon:
    """Ізотетичний (rectilinear) многокутник.

    Зберігає список вершин у порядку обходу. Усі ребра обов'язково
    паралельні координатним осям (горизонтальні або вертикальні).

    Notes
    -----
    Цей клас використовується розширеним алгоритмом sweep-line.
    Для більшості сценаріїв лабораторної роботи достатньо ``Rectangle``.
    """

    points: List[Point] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.points and not self._is_isothetic(self.points):
            raise ValueError(
                "Многокутник не є ізотетичним: усі ребра мають бути "
                "паралельні координатним осям."
            )

    @staticmethod
    def _is_isothetic(points: Sequence[Point]) -> bool:
        """Перевіряє, що всі ребра паралельні осям OX або OY."""

        n = len(points)
        if n < 4:
            return False
        for i in range(n):
            a = points[i]
            b = points[(i + 1) % n]
            same_x = abs(a.x - b.x) < _EPS
            same_y = abs(a.y - b.y) < _EPS
            # Ізотетичне ребро: одна координата збігається, інша — ні.
            if not (same_x ^ same_y):
                return False
        return True

    # --- Конструктори ---------------------------------------------------

    @staticmethod
    def from_rectangle(rect: Rectangle) -> "IsotheticPolygon":
        """Створює ізотетичний многокутник із одного прямокутника."""

        return IsotheticPolygon(list(rect.vertices()))

    # --- Запити ---------------------------------------------------------

    def vertices(self) -> List[Point]:
        """Список вершин у порядку обходу."""

        return list(self.points)

    def edges(self) -> List[Tuple[Point, Point]]:
        """Список ребер як пар (початок, кінець)."""

        n = len(self.points)
        return [(self.points[i], self.points[(i + 1) % n]) for i in range(n)]

    def bounding_box(self) -> Rectangle:
        """Мінімальний охоплюючий прямокутник."""

        if not self.points:
            return Rectangle(0.0, 0.0, 0.0, 0.0)
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return Rectangle(min(xs), min(ys), max(xs), max(ys))

    def horizontal_edges(self) -> List[Tuple[Point, Point]]:
        """Лише горизонтальні ребра — потрібні для sweep-line."""

        result: List[Tuple[Point, Point]] = []
        for a, b in self.edges():
            if abs(a.y - b.y) < _EPS:
                result.append((a, b))
        return result

    def vertical_edges(self) -> List[Tuple[Point, Point]]:
        """Лише вертикальні ребра — потрібні для sweep-line."""

        result: List[Tuple[Point, Point]] = []
        for a, b in self.edges():
            if abs(a.x - b.x) < _EPS:
                result.append((a, b))
        return result

    def __len__(self) -> int:
        return len(self.points)

    # --- Розширені геометричні операції ---------------------------------

    def area(self) -> float:
        """Площа ізотетичного многокутника за O(n) (формула шнурування).

        Для ізотетичного контуру формула Ґаусса спрощується, але загальна
        формула shoelace працює коректно і так само за O(n).
        """

        n = len(self.points)
        if n < 4:
            return 0.0
        total = 0.0
        for i in range(n):
            x1, y1 = self.points[i].x, self.points[i].y
            x2, y2 = self.points[(i + 1) % n].x, self.points[(i + 1) % n].y
            total += x1 * y2 - x2 * y1
        return abs(total) / 2.0

    def perimeter(self) -> float:
        """Сума довжин усіх ребер — O(n)."""

        n = len(self.points)
        if n < 2:
            return 0.0
        total = 0.0
        for i in range(n):
            a = self.points[i]
            b = self.points[(i + 1) % n]
            # Ребра ізотетичні, тож одна різниця нульова.
            total += abs(a.x - b.x) + abs(a.y - b.y)
        return total

    def contains_point(self, p: Point) -> bool:
        """Тест належності точки за правилом непарності (ray casting).

        Промінь випускається вправо від ``p``; рахується кількість
        вертикальних ребер, які перетинає промінь. Парність визначає,
        чи точка всередині. Складність O(n).
        """

        crossings = 0
        for a, b in self.edges():
            if abs(a.x - b.x) < _EPS:
                # Вертикальне ребро на x = a.x, y ∈ [min, max).
                y_lo = min(a.y, b.y)
                y_hi = max(a.y, b.y)
                if y_lo <= p.y < y_hi and a.x > p.x:
                    crossings += 1
        return (crossings % 2) == 1

    def decompose_to_rectangles(self) -> List[Rectangle]:
        """Розкладає многокутник на список непересічних прямокутників.

        Алгоритм горизонтальної розгортки:

        1. Зібрати унікальні y-координати вершин і відсортувати їх
           counting sort (O(n + H_local)).
        2. Між кожною парою сусідніх y-координат сформувати горизонтальну
           смугу. У цій смузі немає внутрішніх вершин, тож кожне
           вертикальне ребро повністю перетинає смугу або не перетинає
           її взагалі.
        3. Зібрати x-координати вертикальних ребер, що перетинають смугу,
           і відсортувати їх counting sort. Парами (x_0,x_1),(x_2,x_3),…
           отримуємо інтервали x, що належать многокутнику.
        4. Об'єднати суміжні смуги з однаковим набором x-інтервалів —
           тоді вони стають єдиним прямокутником.

        Загальна складність: O(n) при обмеженій кількості вершин
        многокутника (вершини бутстрапу — константа).
        """

        n = len(self.points)
        if n < 4:
            return []

        # --- 1. Унікальні відсортовані y-координати (counting sort). ---
        ys_set: set[int] = {int(round(p.y)) for p in self.points}
        if len(ys_set) < 2:
            return []
        y_min = min(ys_set)
        y_max = max(ys_set)
        present = bytearray(y_max - y_min + 2)
        for y in ys_set:
            present[y - y_min] = 1
        ys_sorted: List[int] = [
            y_min + i for i in range(y_max - y_min + 1) if present[i]
        ]

        # --- Зберемо вертикальні ребра одноразово. ---------------------
        verticals: List[Tuple[int, int, int]] = []  # (x, y_lo, y_hi)
        for a, b in self.edges():
            if abs(a.x - b.x) < _EPS:
                x = int(round(a.x))
                y0 = int(round(min(a.y, b.y)))
                y1 = int(round(max(a.y, b.y)))
                if y0 != y1:
                    verticals.append((x, y0, y1))

        if not verticals:
            return []

        x_min_int = min(v[0] for v in verticals)
        x_max_int = max(v[0] for v in verticals)

        rectangles: List[Rectangle] = []
        pending_intervals: Optional[List[Tuple[int, int]]] = None
        pending_y_start: int = 0

        # --- 2/3. Для кожної смуги обчислюємо x-інтервали. -------------
        for k in range(len(ys_sorted) - 1):
            y_lo = ys_sorted[k]
            y_hi = ys_sorted[k + 1]

            # Зібрати x-координати ребер, що перекривають смугу.
            x_bucket = bytearray(x_max_int - x_min_int + 2)
            for x, ey_lo, ey_hi in verticals:
                if ey_lo <= y_lo and ey_hi >= y_hi:
                    x_bucket[x - x_min_int] += 1

            # Послідовність x'ів у зростаючому порядку, з повтореннями.
            xs_sorted: List[int] = []
            for offset in range(len(x_bucket)):
                count = x_bucket[offset]
                if count:
                    xs_sorted.extend([x_min_int + offset] * count)

            # Парний parity: пари (i, i+1) — інтервали всередині.
            intervals: List[Tuple[int, int]] = []
            for i in range(0, len(xs_sorted) - 1, 2):
                lo, hi = xs_sorted[i], xs_sorted[i + 1]
                if lo < hi:
                    intervals.append((lo, hi))

            # --- 4. Об'єднання суміжних смуг. -------------------------
            if pending_intervals is None:
                pending_intervals = intervals
                pending_y_start = y_lo
            elif intervals == pending_intervals:
                # Продовжуємо ту саму смугу.
                continue
            else:
                # Зафіксувати попередню смугу як прямокутники.
                for lo, hi in pending_intervals:
                    rectangles.append(
                        Rectangle(float(lo), float(pending_y_start),
                                  float(hi), float(y_lo))
                    )
                pending_intervals = intervals
                pending_y_start = y_lo

        # Завершальна смуга.
        if pending_intervals:
            y_final = ys_sorted[-1]
            for lo, hi in pending_intervals:
                rectangles.append(
                    Rectangle(float(lo), float(pending_y_start),
                              float(hi), float(y_final))
                )

        return rectangles


# ---------------------------------------------------------------------------
# Фабрики для типових ізотетичних форм (для тестів та демонстрації)
# ---------------------------------------------------------------------------


def make_l_shape(
    x: int, y: int, w: int, h: int, cut_w: int, cut_h: int
) -> IsotheticPolygon:
    """Створює L-подібну фігуру.

    Стартує від прямокутника ``(x, y, w, h)`` і вирізає верхній правий
    кут розміром ``(cut_w, cut_h)``. Повертає 6-вершинний контур у
    напрямку обходу за годинниковою стрілкою (в екранних координатах,
    де y зростає донизу).
    """

    if cut_w <= 0 or cut_h <= 0 or cut_w >= w or cut_h >= h:
        raise ValueError("Параметри вирізу мають бути в межах прямокутника")

    pts = [
        Point(x, y),
        Point(x + w - cut_w, y),
        Point(x + w - cut_w, y + cut_h),
        Point(x + w, y + cut_h),
        Point(x + w, y + h),
        Point(x, y + h),
    ]
    return IsotheticPolygon(pts)


def make_u_shape(
    x: int, y: int, w: int, h: int, notch_w: int, notch_h: int
) -> IsotheticPolygon:
    """Створює U-подібну фігуру вирізанням «прорізу» зверху по центру."""

    if notch_w <= 0 or notch_h <= 0 or notch_w >= w or notch_h >= h:
        raise ValueError("Параметри прорізу мають бути в межах прямокутника")
    notch_x0 = x + (w - notch_w) // 2
    notch_x1 = notch_x0 + notch_w
    pts = [
        Point(x, y),
        Point(notch_x0, y),
        Point(notch_x0, y + notch_h),
        Point(notch_x1, y + notch_h),
        Point(notch_x1, y),
        Point(x + w, y),
        Point(x + w, y + h),
        Point(x, y + h),
    ]
    return IsotheticPolygon(pts)


def make_t_shape(
    x: int, y: int, w: int, h: int, stem_w: int, top_h: int
) -> IsotheticPolygon:
    """Створює T-подібну фігуру: горизонтальна планка зверху, стійка вниз."""

    if stem_w <= 0 or top_h <= 0 or stem_w >= w or top_h >= h:
        raise ValueError("Параметри стійки/планки виходять за межі")
    stem_x0 = x + (w - stem_w) // 2
    stem_x1 = stem_x0 + stem_w
    pts = [
        Point(x, y),
        Point(x + w, y),
        Point(x + w, y + top_h),
        Point(stem_x1, y + top_h),
        Point(stem_x1, y + h),
        Point(stem_x0, y + h),
        Point(stem_x0, y + top_h),
        Point(x, y + top_h),
    ]
    return IsotheticPolygon(pts)


def make_cross_shape(
    x: int, y: int, w: int, h: int, arm_w: int, arm_h: int
) -> IsotheticPolygon:
    """Хрест («плюс») — 12 вершин.

    Bounding box: ``(x, y, x+w, y+h)``. Вертикальна перекладина — смуга
    ширини ``arm_w`` по центру; горизонтальна — смуга висоти ``arm_h``
    по центру. Перекладини мають перетинатися (інакше форма
    розпадається на дві окремі), тож ``arm_w < w`` і ``arm_h < h``.
    """

    if arm_w <= 0 or arm_h <= 0 or arm_w >= w or arm_h >= h:
        raise ValueError("Параметри перекладин виходять за межі bbox")

    xv_lo = x + (w - arm_w) // 2
    xv_hi = xv_lo + arm_w
    yh_lo = y + (h - arm_h) // 2
    yh_hi = yh_lo + arm_h

    pts = [
        Point(xv_lo, y),
        Point(xv_hi, y),
        Point(xv_hi, yh_lo),
        Point(x + w, yh_lo),
        Point(x + w, yh_hi),
        Point(xv_hi, yh_hi),
        Point(xv_hi, y + h),
        Point(xv_lo, y + h),
        Point(xv_lo, yh_hi),
        Point(x, yh_hi),
        Point(x, yh_lo),
        Point(xv_lo, yh_lo),
    ]
    return IsotheticPolygon(pts)


def make_staircase_shape(
    x: int, y: int, w: int, h: int, n_steps: int = 5
) -> IsotheticPolygon:
    """Сходинкова форма з ``2·n_steps + 2`` вершинами.

    Сходинки розміром ``w/n_steps × h/n_steps`` піднімаються від
    нижнього правого кута до верхнього лівого. Для ``n_steps == 5``
    отримуємо 12 вершин.
    """

    if n_steps < 1:
        raise ValueError("n_steps має бути ≥ 1")
    if w % n_steps != 0 or h % n_steps != 0:
        # Дозволяємо нерівні сходинки, але робимо їх цілочисловими,
        # «з'їдаючи» залишок останньою (верхньою) сходинкою.
        pass

    step_w = w // n_steps
    step_h = h // n_steps
    if step_w <= 0 or step_h <= 0:
        raise ValueError("Сходинки виходять нульовими")

    pts: List[Point] = [Point(x, y + h), Point(x + w, y + h)]
    # Піднімаємось сходинками: вгору на step_h, потім ліворуч на step_w.
    cur_x = x + w
    cur_y = y + h
    for i in range(1, n_steps + 1):
        # Останню сходинку «вирівнюємо» точно у верхній лівий кут,
        # щоб уникнути накопиченої похибки округлення.
        next_y = y if i == n_steps else cur_y - step_h
        next_x = x if i == n_steps else cur_x - step_w
        pts.append(Point(cur_x, next_y))
        pts.append(Point(next_x, next_y))
        cur_x = next_x
        cur_y = next_y
    return IsotheticPolygon(pts)


def make_double_notch_shape(
    x: int, y: int, w: int, h: int, notch_w: int, notch_h: int
) -> IsotheticPolygon:
    """Прямокутник із двома симетричними вирізами зверху — 12 вершин."""

    if notch_w <= 0 or notch_h <= 0 or notch_h >= h:
        raise ValueError("Параметри вирізів виходять за межі bbox")
    # Між двома вирізами та з обох боків залишаємо принаймні
    # `gap` пікселів, інакше форма вироджується.
    gap_total = w - 2 * notch_w
    if gap_total < 3:
        raise ValueError("Вирізи занадто широкі для bbox")
    side_gap = gap_total // 3
    if side_gap < 1:
        raise ValueError("Замало місця для вирізів")

    notch1_x0 = x + side_gap
    notch1_x1 = notch1_x0 + notch_w
    notch2_x1 = x + w - side_gap
    notch2_x0 = notch2_x1 - notch_w
    if notch1_x1 >= notch2_x0:
        raise ValueError("Вирізи перетинаються")

    pts = [
        Point(x, y),
        Point(notch1_x0, y),
        Point(notch1_x0, y + notch_h),
        Point(notch1_x1, y + notch_h),
        Point(notch1_x1, y),
        Point(notch2_x0, y),
        Point(notch2_x0, y + notch_h),
        Point(notch2_x1, y + notch_h),
        Point(notch2_x1, y),
        Point(x + w, y),
        Point(x + w, y + h),
        Point(x, y + h),
    ]
    return IsotheticPolygon(pts)


def rectangles_total_vertex_count(rects: Iterable[Rectangle]) -> int:
    """Повертає N = 4 * m — загальну кількість вершин для оцінки O(N)."""

    return 4 * sum(1 for _ in rects)
