"""Тести для головного алгоритму :func:`intersect_rectangles_linear`."""

from __future__ import annotations

import pytest

from src.core.geometry import Rectangle
from src.core.intersection import intersect_rectangles_linear


class TestIntersectRectanglesLinear:
    """Перетин m прямокутників за O(N)."""

    def test_empty_list_returns_none(self) -> None:
        assert intersect_rectangles_linear([]) is None

    def test_single_rectangle_returns_itself(self) -> None:
        rect = Rectangle(10, 20, 30, 40)
        assert intersect_rectangles_linear([rect]) == rect

    def test_two_overlapping(self) -> None:
        rects = [
            Rectangle(0, 0, 50, 50),
            Rectangle(25, 25, 75, 75),
        ]
        result = intersect_rectangles_linear(rects)
        assert result == Rectangle(25, 25, 50, 50)

    def test_three_with_common_core(self) -> None:
        rects = [
            Rectangle(0, 0, 100, 100),
            Rectangle(10, 10, 80, 90),
            Rectangle(20, 20, 60, 70),
        ]
        result = intersect_rectangles_linear(rects)
        assert result == Rectangle(20, 20, 60, 70)

    def test_disjoint_returns_none(self) -> None:
        rects = [
            Rectangle(0, 0, 10, 10),
            Rectangle(50, 50, 60, 60),
        ]
        assert intersect_rectangles_linear(rects) is None

    def test_touch_returns_none(self) -> None:
        rects = [
            Rectangle(0, 0, 10, 10),
            Rectangle(10, 0, 20, 10),
        ]
        assert intersect_rectangles_linear(rects) is None

    def test_many_rectangles_with_shared_core(self) -> None:
        # 200 прямокутників, що всі покривають квадрат [40,60]×[40,60].
        rects = [Rectangle(i, i, 100 - i, 100 - i) for i in range(40)]
        result = intersect_rectangles_linear(rects)
        assert result == Rectangle(39, 39, 61, 61)

    def test_one_outlier_kills_intersection(self) -> None:
        rects = [Rectangle(0, 0, 100, 100) for _ in range(10)]
        rects.append(Rectangle(200, 200, 300, 300))
        assert intersect_rectangles_linear(rects) is None

    def test_result_area_correct(self) -> None:
        rects = [
            Rectangle(0, 0, 60, 80),
            Rectangle(10, 5, 70, 90),
        ]
        result = intersect_rectangles_linear(rects)
        assert result is not None
        assert result.area() == pytest.approx(50 * 75)


class TestLinearityProperty:
    """Властивості, що випливають із лінійного алгоритму."""

    def test_order_independence(self) -> None:
        rects = [
            Rectangle(0, 0, 100, 100),
            Rectangle(20, 30, 80, 90),
            Rectangle(10, 10, 70, 70),
        ]
        a = intersect_rectangles_linear(rects)
        b = intersect_rectangles_linear(list(reversed(rects)))
        assert a == b

    def test_associativity_like(self) -> None:
        # Перетин (A ∩ B) ∩ C повинен дорівнювати перетину A ∩ B ∩ C.
        a = Rectangle(0, 0, 100, 100)
        b = Rectangle(20, 20, 80, 80)
        c = Rectangle(30, 10, 70, 90)
        single = intersect_rectangles_linear([a, b, c])
        pair = a.intersection(b)
        assert pair is not None
        chained = pair.intersection(c)
        assert single == chained
