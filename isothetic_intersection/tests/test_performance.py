"""Автоматична перевірка лінійності O(N).

Запускає головний алгоритм на двох масштабах ``N`` і ``2N``, а потім
перевіряє, що час подвоюється у межах розумного відхилення. Для
згладжування шумів кожен запуск повторюється кілька разів і береться
медіана.
"""

from __future__ import annotations

import statistics
import time

import pytest

from src.core.intersection import intersect_rectangles_linear
from src.core.polygon_intersection import intersect_polygons_linear
from src.io_modes.random_generator import (
    generate_cooperating_polygons,
    generate_cooperating_rectangles,
    generate_random_rectangles,
)


def _measure(count: int, repeats: int = 7) -> float:
    """Медіана часу виконання у мікросекундах.

    Використовуємо «співпрацюючі» прямокутники, щоб уникнути ранніх
    виходів алгоритму через порожній перетин: тільки тоді ми фактично
    міряємо вартість обходу всіх N вершин.
    """

    rects = generate_cooperating_rectangles(count=count, seed=42)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        intersect_rectangles_linear(rects)
        timings.append((time.perf_counter() - start) * 1_000_000)
    return statistics.median(timings)


class TestLinearity:
    """Час має масштабуватися лінійно."""

    @pytest.mark.parametrize("base", [5_000, 10_000])
    def test_ratio_roughly_two(self, base: int) -> None:
        # «Прогрів» — інтерпретатору потрібно завантажити модулі.
        _measure(200)

        t_n = _measure(base)
        t_2n = _measure(base * 2)

        # Якщо обидва значення < 100 мкс — шуми Windows-таймера
        # домінують над сигналом, тест пропускаємо.
        if t_n < 100 or t_2n < 100:
            pytest.skip("Часи занадто малі, шуми домінують")

        ratio = t_2n / t_n
        # Очікуємо ≈ 2 із запасом на дисперсію (CI/слабкі машини).
        assert 1.3 < ratio < 3.2, f"Лінійність порушена: t(2N)/t(N) = {ratio:.2f}"

    def test_large_input_under_budget(self) -> None:
        # Для N = 10⁴ обчислення має зайняти суттєво менше 100 мс
        # навіть у «найгіршому» випадку, коли всі прямокутники
        # співпрацюють і алгоритм робить N повних ітерацій.
        rects = generate_cooperating_rectangles(count=10_000, seed=7)
        start = time.perf_counter()
        intersect_rectangles_linear(rects)
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert elapsed_ms < 100.0, f"Очікувалось <100 мс, отримано {elapsed_ms:.2f}"

    def test_random_disjoint_is_also_fast(self) -> None:
        # Випадкові прямокутники зазвичай дають порожній перетин,
        # тож завдяки ранньому виходу алгоритм має фінішувати дуже швидко.
        rects = generate_random_rectangles(
            count=10_000, canvas_width=960, canvas_height=800, seed=11
        )
        start = time.perf_counter()
        intersect_rectangles_linear(rects)
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert elapsed_ms < 100.0


# ---------------------------------------------------------------------------
# Лінійність для довільних ізотетичних многокутників
# ---------------------------------------------------------------------------


def _measure_polygons(count: int, repeats: int = 5) -> float:
    """Медіана часу :func:`intersect_polygons_linear` у мікросекундах.

    Використовуємо «співпрацюючі» многокутники, щоб гарантувати, що
    основна робота алгоритму (декомпозиція + AND масок) виконується
    повністю — без раннього виходу через порожній перетин.
    """

    polys = generate_cooperating_polygons(count=count, seed=42)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        intersect_polygons_linear(polys)
        timings.append((time.perf_counter() - start) * 1_000_000)
    return statistics.median(timings)


class TestPolygonLinearity:
    """Лінійність для довільних ізотетичних многокутників.

    Алгоритм :func:`intersect_polygons_linear` має складність O(N) із
    дуже відчутною константою (W·H = 768·000 пікселів на маску), тож
    при малих ``N`` константна частина домінує і ratio < 2. Тому
    тестуємо лише на достатньо великих базах, де per-polygon робота
    дійсно лінійна, та з широкими межами на ratio: ми виявляємо
    квадратичну деградацію, а не верифікуємо точний коефіцієнт.
    """

    @pytest.mark.parametrize("base", [400, 800])
    def test_polygon_intersection_linear(self, base: int) -> None:
        # Повноцінний прогрів — підвантажуємо модулі та warm-cache
        # numpy для масок W·H.
        for _ in range(3):
            _measure_polygons(100)

        t_n = _measure_polygons(base)
        t_2n = _measure_polygons(base * 2)

        if t_n < 1000 or t_2n < 1000:
            pytest.skip("Часи занадто малі, шуми домінують")

        ratio = t_2n / t_n
        # Верхня межа 3.0 виключає квадратичну деградацію
        # (де ratio дорівнювало б 4); нижня межа 0.7 — захист від
        # випадків, коли мала per-polygon робота поступається сталій
        # частині (це теж лінійність, але «знизу»).
        assert 0.7 < ratio < 3.0, (
            f"Лінійність порушена: t(2N)/t(N) = {ratio:.2f}"
        )
