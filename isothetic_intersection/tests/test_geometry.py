"""Тести для модуля :mod:`src.core.geometry`."""

from __future__ import annotations

import pytest

from src.core.geometry import (
    IsotheticPolygon,
    Point,
    Rectangle,
    make_cross_shape,
    make_double_notch_shape,
    make_staircase_shape,
)


class TestRectangleBasics:
    """Базові операції над прямокутниками."""

    def test_area_positive(self) -> None:
        rect = Rectangle(0, 0, 10, 5)
        assert rect.area() == pytest.approx(50.0)

    def test_area_empty(self) -> None:
        rect = Rectangle(0, 0, 0, 10)
        assert rect.is_empty()
        assert rect.area() == 0.0

    def test_from_corners_swaps(self) -> None:
        rect = Rectangle.from_corners(50, 30, 10, 80)
        assert rect.x_min == 10
        assert rect.y_min == 30
        assert rect.x_max == 50
        assert rect.y_max == 80


class TestRectangleIntersection:
    """Перетин двох прямокутників — граничні випадки."""

    def test_overlap(self) -> None:
        a = Rectangle(0, 0, 10, 10)
        b = Rectangle(5, 5, 15, 15)
        result = a.intersection(b)
        assert result == Rectangle(5, 5, 10, 10)
        assert a.intersects(b)

    def test_full_containment(self) -> None:
        outer = Rectangle(0, 0, 100, 100)
        inner = Rectangle(20, 30, 40, 50)
        assert outer.intersection(inner) == inner

    def test_touch_edge_is_not_intersection(self) -> None:
        # Прямокутники, що дотикаються ребрами, не мають
        # двовимірного перетину.
        a = Rectangle(0, 0, 10, 10)
        b = Rectangle(10, 0, 20, 10)
        assert a.intersection(b) is None
        assert not a.intersects(b)

    def test_no_overlap(self) -> None:
        a = Rectangle(0, 0, 5, 5)
        b = Rectangle(50, 50, 60, 60)
        assert a.intersection(b) is None
        assert not a.intersects(b)

    def test_identical(self) -> None:
        a = Rectangle(10, 20, 30, 40)
        assert a.intersection(a) == a


class TestPointAndContains:
    def test_contains_point_interior(self) -> None:
        rect = Rectangle(0, 0, 100, 100)
        assert rect.contains_point(Point(50, 50))

    def test_contains_point_border(self) -> None:
        rect = Rectangle(0, 0, 100, 100)
        assert rect.contains_point(Point(0, 50))
        assert rect.contains_point(Point(100, 50))


class TestIsotheticPolygon:
    def test_from_rectangle_has_four_vertices(self) -> None:
        poly = IsotheticPolygon.from_rectangle(Rectangle(0, 0, 10, 10))
        assert len(poly) == 4

    def test_bounding_box(self) -> None:
        poly = IsotheticPolygon.from_rectangle(Rectangle(5, 10, 20, 30))
        bbox = poly.bounding_box()
        assert bbox == Rectangle(5, 10, 20, 30)

    def test_non_isothetic_raises(self) -> None:
        with pytest.raises(ValueError):
            IsotheticPolygon(
                [Point(0, 0), Point(10, 5), Point(10, 10), Point(0, 10)]
            )

    def test_horizontal_and_vertical_edges(self) -> None:
        poly = IsotheticPolygon.from_rectangle(Rectangle(0, 0, 10, 10))
        h = poly.horizontal_edges()
        v = poly.vertical_edges()
        assert len(h) == 2
        assert len(v) == 2


class TestComplex12VertexShapes:
    """Перевірка нових 12-вершинних форм."""

    def test_cross_has_12_vertices(self) -> None:
        cross = make_cross_shape(0, 0, 300, 300, 100, 100)
        assert len(cross.vertices()) == 12

    def test_cross_area_matches_arm_formula(self) -> None:
        # area(хрест) = arm_w·h + arm_h·w - arm_w·arm_h
        cross = make_cross_shape(0, 0, 300, 300, 100, 100)
        assert cross.area() == pytest.approx(100 * 300 + 100 * 300 - 100 * 100)

    def test_cross_bounding_box(self) -> None:
        cross = make_cross_shape(50, 30, 200, 180, 60, 40)
        bbox = cross.bounding_box()
        assert bbox == Rectangle(50, 30, 250, 210)

    def test_cross_invalid_arms_raise(self) -> None:
        with pytest.raises(ValueError):
            make_cross_shape(0, 0, 100, 100, 150, 50)

    def test_staircase_default_5_steps_has_12_vertices(self) -> None:
        stairs = make_staircase_shape(0, 0, 500, 500, n_steps=5)
        assert len(stairs.vertices()) == 12

    def test_staircase_area_is_triangular_sum(self) -> None:
        # 5 сходинок 100×100 → area = (1+2+3+4+5)·100² = 150000.
        stairs = make_staircase_shape(0, 0, 500, 500, n_steps=5)
        assert stairs.area() == pytest.approx(150000.0)

    def test_staircase_bounding_box(self) -> None:
        stairs = make_staircase_shape(100, 200, 300, 300, n_steps=3)
        bbox = stairs.bounding_box()
        assert bbox == Rectangle(100, 200, 400, 500)

    def test_double_notch_has_12_vertices(self) -> None:
        notch = make_double_notch_shape(0, 0, 400, 300, 80, 100)
        assert len(notch.vertices()) == 12

    def test_double_notch_area(self) -> None:
        # area = w·h - 2·notch_w·notch_h.
        notch = make_double_notch_shape(0, 0, 400, 300, 80, 100)
        assert notch.area() == pytest.approx(400 * 300 - 2 * 80 * 100)

    def test_double_notch_invalid_raises(self) -> None:
        # Вирізи завеликі — мають перетнутися.
        with pytest.raises(ValueError):
            make_double_notch_shape(0, 0, 100, 100, 60, 30)

    @pytest.mark.parametrize(
        "factory_call",
        [
            lambda: make_cross_shape(10, 10, 200, 200, 80, 80),
            lambda: make_staircase_shape(20, 20, 400, 400, n_steps=5),
            lambda: make_double_notch_shape(30, 30, 400, 300, 80, 100),
        ],
    )
    def test_all_complex_shapes_isothetic(self, factory_call) -> None:
        # Виклик не повинен кидати ValueError — це означає, що
        # _validate_isothetic визнав контур валідним.
        poly = factory_call()
        # Альтернація H/V має бути дотримана.
        h = poly.horizontal_edges()
        v = poly.vertical_edges()
        assert len(h) + len(v) == len(poly.vertices())
