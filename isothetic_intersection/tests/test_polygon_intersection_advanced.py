"""Розширені тести крайніх випадків для перетину ізотетичних многокутників."""

from __future__ import annotations

import pytest

from src.core.geometry import (
    IsotheticPolygon,
    Point,
    Rectangle,
    make_cross_shape,
    make_double_notch_shape,
    make_l_shape,
    make_staircase_shape,
    make_u_shape,
)
from src.core.polygon_intersection import (
    area_of_polygon_intersection,
    intersect_polygons_linear,
    perimeter_of_polygon_intersection,
)


class TestComplexShapes:
    """Перевірка кількості вершин для 12-вершинних фігур."""

    def test_cross_has_12_vertices(self) -> None:
        cross = make_cross_shape(0, 0, 300, 300, 100, 100)
        assert len(cross.vertices()) == 12

    def test_staircase_5_steps_has_12_vertices(self) -> None:
        stairs = make_staircase_shape(0, 0, 500, 500, n_steps=5)
        assert len(stairs.vertices()) == 12

    def test_double_notch_has_12_vertices(self) -> None:
        notch = make_double_notch_shape(0, 0, 400, 300, 80, 100)
        assert len(notch.vertices()) == 12


class TestNonConvexIntersections:
    """Неопуклі та «складні» сценарії перетину."""

    def test_l_and_mirror_l(self) -> None:
        # Дві L-форми з протилежно вирізаними кутами — перетин
        # має непорожню площу.
        a = make_l_shape(100, 100, 200, 200, 100, 100)
        b = make_l_shape(150, 150, 200, 200, 100, 100)
        result = intersect_polygons_linear([a, b])
        assert len(result) >= 1
        area = sum(r.area() for r in result)
        assert area > 0

    def test_u_and_rect_covers_notch_gives_two_strips(self) -> None:
        # U-форма з широкою впадиною + прямокутник, що накриває
        # центральну частину впадини, → перетин розпадається на дві
        # «ноги» U.
        u = make_u_shape(100, 100, 300, 300, 100, 200)
        rect = IsotheticPolygon.from_rectangle(
            Rectangle(150, 50, 350, 250)
        )
        result = intersect_polygons_linear([u, rect])
        assert len(result) >= 2

    def test_100_identical_l_shapes(self) -> None:
        # 100 копій однієї L-форми → перетин дорівнює самій L-формі.
        L = make_l_shape(100, 100, 300, 300, 150, 150)
        polys = [L for _ in range(100)]
        area = area_of_polygon_intersection(polys)
        # area(L) = 300² - 150² = 90000 - 22500 = 67500.
        assert area == pytest.approx(67500.0, rel=0.01)

    def test_cross_intersected_with_rectangle(self) -> None:
        # Перетин хреста з прямокутником, що покриває весь bbox
        # хреста, дорівнює площі хреста.
        cross = make_cross_shape(100, 100, 300, 300, 100, 100)
        big = IsotheticPolygon.from_rectangle(
            Rectangle(50, 50, 450, 450)
        )
        rects = intersect_polygons_linear([cross, big])
        # area(cross) = 100·300 + 100·300 - 100·100 = 50000.
        assert sum(r.area() for r in rects) == pytest.approx(50000.0)

    def test_perimeter_after_complex_intersection(self) -> None:
        # Перетин 12-вершинної фігури з прямокутником: периметр
        # обчислюється без помилок і > 0.
        notch = make_double_notch_shape(100, 100, 400, 300, 80, 100)
        rect = IsotheticPolygon.from_rectangle(
            Rectangle(150, 50, 450, 350)
        )
        p = perimeter_of_polygon_intersection([notch, rect])
        assert p > 0


class TestValidation:
    """Валідація вхідних даних многокутника."""

    def test_non_isothetic_raises(self) -> None:
        with pytest.raises(ValueError):
            IsotheticPolygon([
                Point(0, 0), Point(10, 5), Point(10, 10), Point(0, 10),
            ])

    def test_odd_vertex_count_raises(self) -> None:
        # Ізотетичний многокутник завжди має парну кількість вершин;
        # 3 точки не утворюють замкненого ортогонального контуру.
        with pytest.raises(ValueError):
            IsotheticPolygon([
                Point(0, 0), Point(10, 0), Point(10, 10),
            ])
