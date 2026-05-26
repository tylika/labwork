"""Тести для розширеного алгоритму перетину довільних ізотетичних многокутників."""

from __future__ import annotations

import pytest

from src.core.geometry import (
    IsotheticPolygon,
    Point,
    Rectangle,
    make_l_shape,
    make_t_shape,
    make_u_shape,
)
from src.core.polygon_intersection import (
    area_of_polygon_intersection,
    intersect_polygons_linear,
    intersect_polygons_sweepline,
    perimeter_of_polygon_intersection,
)
from src.io_modes.random_generator import generate_cooperating_polygons


# ---------------------------------------------------------------------------
# Розклад на прямокутники (decompose_to_rectangles)
# ---------------------------------------------------------------------------


class TestDecomposition:
    """Перевірка коректності горизонтальної декомпозиції на прямокутники."""

    def test_rectangle_decomposes_to_self(self) -> None:
        rect = Rectangle(0, 0, 50, 30)
        poly = IsotheticPolygon.from_rectangle(rect)
        parts = poly.decompose_to_rectangles()
        assert len(parts) == 1
        assert parts[0] == rect

    def test_l_shape_decomposes_to_two_rectangles(self) -> None:
        # L-форма має складатися рівно з 2 елементарних прямокутників:
        # «верхній» (з вирізом) і «нижній» (повна ширина).
        L = make_l_shape(0, 0, 100, 100, 40, 40)
        parts = L.decompose_to_rectangles()
        assert len(parts) == 2
        # Сумарна площа має дорівнювати площі L-форми (10000 - 1600).
        assert sum(p.area() for p in parts) == pytest.approx(8400.0)

    def test_u_shape_decomposes_to_three_rectangles(self) -> None:
        U = make_u_shape(0, 0, 100, 100, 30, 50)
        parts = U.decompose_to_rectangles()
        assert len(parts) == 3
        # Площа U = 10000 - 30 * 50 = 8500.
        assert sum(p.area() for p in parts) == pytest.approx(8500.0)

    def test_t_shape_decomposes_to_two_rectangles(self) -> None:
        # T = верхня планка + стійка вниз → 2 елементарні прямокутники.
        T = make_t_shape(0, 0, 100, 100, 30, 40)
        parts = T.decompose_to_rectangles()
        assert len(parts) == 2
        # Площа T = 100·40 + 30·60 = 4000 + 1800 = 5800.
        assert sum(p.area() for p in parts) == pytest.approx(5800.0)


# ---------------------------------------------------------------------------
# Базові операції на полігонах
# ---------------------------------------------------------------------------


class TestPolygonOperations:
    """Площа, периметр, належність точки."""

    def test_l_shape_area_matches_formula(self) -> None:
        L = make_l_shape(10, 20, 200, 100, 80, 30)
        # area = 200·100 - 80·30 = 20000 - 2400.
        assert L.area() == pytest.approx(17600.0)

    def test_l_shape_perimeter(self) -> None:
        # Периметр L = 2·(w + h) (вирізаний кут зберігає сумарну довжину).
        L = make_l_shape(0, 0, 100, 100, 40, 30)
        assert L.perimeter() == pytest.approx(400.0)

    def test_contains_point_inside(self) -> None:
        L = make_l_shape(0, 0, 100, 100, 40, 40)
        assert L.contains_point(Point(10, 10))   # лівий верх — у L
        assert L.contains_point(Point(80, 80))   # правий низ — у L

    def test_contains_point_outside(self) -> None:
        L = make_l_shape(0, 0, 100, 100, 40, 40)
        # Точка у вирізаному куті — поза L.
        assert not L.contains_point(Point(80, 10))


# ---------------------------------------------------------------------------
# Перетин: різні комбінації фігур
# ---------------------------------------------------------------------------


class TestPolygonIntersection:
    """Перевірка інтерфейсу :func:`intersect_polygons_linear`."""

    def test_empty_input_returns_empty(self) -> None:
        assert intersect_polygons_linear([]) == []

    def test_single_polygon_returns_self_decomposition(self) -> None:
        L = make_l_shape(0, 0, 100, 100, 40, 40)
        rects = intersect_polygons_linear([L])
        # Перетин одного полігона з нічим = сам полігон. Розклад має
        # ту саму сумарну площу.
        assert sum(r.area() for r in rects) == pytest.approx(L.area())

    def test_l_intersected_with_rectangle(self) -> None:
        L = make_l_shape(100, 100, 200, 200, 80, 80)
        R = IsotheticPolygon.from_rectangle(Rectangle(120, 120, 280, 280))
        rects = intersect_polygons_linear([L, R])
        # Очікувана площа: 6000 (верх) + 16000 (низ) = 22000.
        assert sum(r.area() for r in rects) == pytest.approx(22000.0)

    def test_two_l_shapes_give_non_convex_intersection(self) -> None:
        # Підбираємо L-форми так, що їхній перетин — теж L-подібний.
        L1 = make_l_shape(50, 50, 300, 300, 150, 150)
        L2 = make_l_shape(100, 100, 300, 300, 100, 100)
        rects = intersect_polygons_linear([L1, L2])
        assert len(rects) >= 2  # >= 2 прямокутники → результат неопуклий
        # Сумарна площа має співпасти з прямою «маскою AND» через сирий numpy:
        import numpy as np
        mask1 = np.zeros((400, 400), dtype=np.bool_)
        for p in L1.decompose_to_rectangles():
            mask1[int(p.y_min):int(p.y_max), int(p.x_min):int(p.x_max)] = True
        mask2 = np.zeros((400, 400), dtype=np.bool_)
        for p in L2.decompose_to_rectangles():
            mask2[int(p.y_min):int(p.y_max), int(p.x_min):int(p.x_max)] = True
        expected_area = int((mask1 & mask2).sum())
        assert sum(r.area() for r in rects) == pytest.approx(float(expected_area))

    def test_three_u_shapes_with_guaranteed_core(self) -> None:
        # Три U-форми навколо центра 480·400 — використовуємо
        # генератор спільного перетину.
        polys = generate_cooperating_polygons(3, seed=2)
        rects = intersect_polygons_linear(polys)
        assert rects, "Гарантований спільний перетин має бути непорожнім"
        # Площа має бути ≥ площі ядра 40·40 = 1600.
        assert sum(r.area() for r in rects) >= 1600.0

    def test_disjoint_polygons_return_empty(self) -> None:
        A = IsotheticPolygon.from_rectangle(Rectangle(0, 0, 50, 50))
        B = IsotheticPolygon.from_rectangle(Rectangle(200, 200, 300, 300))
        assert intersect_polygons_linear([A, B]) == []

    def test_sweepline_matches_linear_area(self) -> None:
        # Альтернативний sweep-line має давати ту саму сумарну площу.
        polys = generate_cooperating_polygons(5, seed=11)
        area_mask = sum(r.area() for r in intersect_polygons_linear(polys))
        area_sweep = sum(r.area() for r in intersect_polygons_sweepline(polys))
        assert area_sweep == pytest.approx(area_mask)


# ---------------------------------------------------------------------------
# Периметр та похідні характеристики
# ---------------------------------------------------------------------------


class TestPerimeterAndArea:
    """Похідні характеристики перетину."""

    def test_perimeter_of_single_rectangle(self) -> None:
        R = IsotheticPolygon.from_rectangle(Rectangle(0, 0, 100, 60))
        # Периметр одного прямокутника 2·(100+60) = 320.
        assert perimeter_of_polygon_intersection([R]) == pytest.approx(320.0)

    def test_perimeter_of_empty_intersection(self) -> None:
        A = IsotheticPolygon.from_rectangle(Rectangle(0, 0, 50, 50))
        B = IsotheticPolygon.from_rectangle(Rectangle(200, 200, 300, 300))
        assert perimeter_of_polygon_intersection([A, B]) == 0.0

    def test_perimeter_of_l_intersection(self) -> None:
        L = make_l_shape(100, 100, 200, 200, 80, 80)
        R = IsotheticPolygon.from_rectangle(Rectangle(120, 120, 280, 280))
        # Це L-подібний перетин; його периметр обчислюємо через свою
        # ж формулу шнурування (як для самого L) і звіряємо.
        p = perimeter_of_polygon_intersection([L, R])
        # Очікуваний контур: прямокутник 160·160 із вирізом 60·60 у
        # верхньому правому → периметр = 2·(160+160) = 640.
        assert p == pytest.approx(640.0)

    def test_area_helper_matches_sum_of_rectangles(self) -> None:
        polys = generate_cooperating_polygons(4, seed=3)
        area = area_of_polygon_intersection(polys)
        rects = intersect_polygons_linear(polys)
        assert area == pytest.approx(sum(r.area() for r in rects))


# ---------------------------------------------------------------------------
# Counting sort (без sorted/sort/heapq) — окремий smoke-тест
# ---------------------------------------------------------------------------


class TestBucketSort:
    """Перевірка модуля :mod:`src.core.bucket_sort` як основи O(N+K)."""

    def test_counting_sort_ints(self) -> None:
        from src.core.bucket_sort import counting_sort_ints

        result = counting_sort_ints([5, 3, 1, 4, 1, 5, 2], max_value=5)
        assert result == [1, 1, 2, 3, 4, 5, 5]

    def test_counting_sort_by_key_is_stable(self) -> None:
        from src.core.bucket_sort import counting_sort_by_key

        items = [("a", 1), ("b", 0), ("c", 1), ("d", 0)]
        result = counting_sort_by_key(items, key=lambda t: t[1], max_key=1)
        # У межах одного ключа порядок зберігається.
        assert result == [("b", 0), ("d", 0), ("a", 1), ("c", 1)]
