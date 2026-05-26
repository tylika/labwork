"""Бенчмарк продуктивності для O(N) алгоритмів перетину.

Реалізує:

* окремий **прогрів** перед основними замірами (підвантаження модулів,
  тригер JIT-подібних оптимізацій numpy, прогрів кешу);
* запуск алгоритму для кількох типів фігур і кількох розмірів;
* збереження звіту у текстовому форматі, CSV та PNG-графіку
  (matplotlib опціональний — graceful fallback, якщо не встановлений).

Тестова машина (фіксована для відтворюваності звіту):
    AMD Ryzen 5 Pro 4650U (6 ядер / 12 потоків), 16 GB DDR4,
    Windows 11 / Python 3.11.
"""

from __future__ import annotations

import csv
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.core.intersection import intersect_rectangles_linear
from src.core.polygon_intersection import intersect_polygons_linear
from src.io_modes.random_generator import (
    generate_cooperating_polygons,
    generate_cooperating_rectangles,
    generate_random_isothetic_polygons,
    generate_random_rectangles,
)

__all__ = [
    "run_benchmark",
    "format_benchmark_report",
    "BenchmarkRow",
    "BenchmarkReport",
    "CPU_INFO",
]


CPU_INFO: str = "AMD Ryzen 5 Pro 4650U (6 ядер / 12 потоків)"
DEFAULT_SIZES: List[int] = [100, 500, 1000, 5000, 10000]
DEFAULT_SHAPES: List[str] = ["rect", "L_U", "complex"]


@dataclass
class BenchmarkRow:
    """Один рядок результатів — для конкретного типу фігур і розміру."""

    n: int
    shape: str
    elapsed_us: List[float] = field(default_factory=list)

    @property
    def median_us(self) -> float:
        return statistics.median(self.elapsed_us) if self.elapsed_us else 0.0

    @property
    def median_ms(self) -> float:
        return self.median_us / 1000.0

    @property
    def min_us(self) -> float:
        return min(self.elapsed_us) if self.elapsed_us else 0.0

    @property
    def max_us(self) -> float:
        return max(self.elapsed_us) if self.elapsed_us else 0.0

    @property
    def per_n_ns(self) -> float:
        """Час на один елемент (нс/N) — має бути приблизно константним."""

        return (self.median_us * 1000.0) / max(1, self.n)


@dataclass
class BenchmarkReport:
    cpu: str
    platform_str: str
    python_str: str
    rows: List[BenchmarkRow]

    # ------------------------------------------------------------------
    # Експорт
    # ------------------------------------------------------------------

    def to_csv(self, path: Path) -> None:
        """Зберігає всі вимірювання у CSV."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "shape", "n", "median_ms", "min_ms", "max_ms",
                "per_N_ns", "repeats",
            ])
            for row in self.rows:
                writer.writerow([
                    row.shape,
                    row.n,
                    f"{row.median_ms:.4f}",
                    f"{row.min_us / 1000.0:.4f}",
                    f"{row.max_us / 1000.0:.4f}",
                    f"{row.per_n_ns:.2f}",
                    len(row.elapsed_us),
                ])

    def save_plot(self, path: Path) -> None:
        """Зберігає графік ``час(N)`` для кожного типу фігур.

        Викликає ``ImportError``, якщо matplotlib не встановлений —
        викликач повинен це коректно обробити.
        """

        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        by_shape: Dict[str, List[BenchmarkRow]] = {}
        for row in self.rows:
            by_shape.setdefault(row.shape, []).append(row)

        path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
        for shape, rows in by_shape.items():
            xs = [r.n for r in rows]
            ys = [r.median_ms for r in rows]
            ax.plot(xs, ys, marker="o", label=shape)
        ax.set_xlabel("N (кількість фігур)")
        ax.set_ylabel("Час, мс (медіана)")
        ax.set_title(f"Лінійність O(N) — {self.cpu}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Прогрів та підготовка входів
# ---------------------------------------------------------------------------


def _warmup_pass() -> None:
    """Холостий запуск, що знімає вартість «холодного» першого виміру."""

    rects = generate_cooperating_rectangles(200, seed=1)
    for _ in range(3):
        intersect_rectangles_linear(rects)
    polys = generate_cooperating_polygons(20, seed=1)
    for _ in range(3):
        intersect_polygons_linear(polys)


def _prepare_inputs(n: int, shape: str):
    if shape == "rect":
        return generate_cooperating_rectangles(count=n, seed=42)
    if shape == "L_U":
        return generate_cooperating_polygons(count=n, seed=42)
    if shape == "complex":
        return generate_random_isothetic_polygons(
            count=n, complexity=12, seed=42
        )
    raise ValueError(f"Невідомий тип фігур: {shape}")


def _run_algorithm(inputs, shape: str) -> None:
    if shape == "rect":
        intersect_rectangles_linear(inputs)
    else:
        intersect_polygons_linear(inputs)


# ---------------------------------------------------------------------------
# Основний API
# ---------------------------------------------------------------------------


def run_benchmark(
    sizes: Optional[List[int]] = None,
    shapes: Optional[List[str]] = None,
    repeats: int = 5,
) -> BenchmarkReport:
    """Запускає бенчмарк для заданих розмірів і типів фігур.

    Parameters
    ----------
    sizes : Optional[List[int]]
        Розміри ``N``. Default: ``[100, 500, 1000, 5000, 10000]``.
    shapes : Optional[List[str]]
        Типи фігур. Default: ``["rect", "L_U", "complex"]``.
    repeats : int
        Кількість запусків після прогріву (медіана їх часів).
    """

    if sizes is None:
        sizes = list(DEFAULT_SIZES)
    if shapes is None:
        shapes = list(DEFAULT_SHAPES)

    # Прогрів — окремий блок перед основними вимірами. Витрати на нього
    # не потрапляють у звіт.
    _warmup_pass()

    rows: List[BenchmarkRow] = []
    for shape in shapes:
        for n in sizes:
            inputs = _prepare_inputs(n, shape)
            row = BenchmarkRow(n=n, shape=shape)
            for _ in range(repeats):
                start = time.perf_counter()
                _run_algorithm(inputs, shape)
                row.elapsed_us.append(
                    (time.perf_counter() - start) * 1_000_000
                )
            rows.append(row)

    return BenchmarkReport(
        cpu=CPU_INFO,
        platform_str=platform.platform(),
        python_str=platform.python_version(),
        rows=rows,
    )


def format_benchmark_report(report: BenchmarkReport) -> str:
    """Текстовий звіт для діалогу і логування."""

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("  БЕНЧМАРК ПЕРЕТИНУ m ІЗОТЕТИЧНИХ МНОГОКУТНИКІВ")
    lines.append(f"  Процесор: {report.cpu}")
    lines.append(f"  Платформа: {report.platform_str}")
    lines.append(f"  Python: {report.python_str}")
    lines.append("=" * 78)
    header = (
        f"{'Тип':<10} {'N':>8} {'медіана, мс':>14} "
        f"{'min, мс':>10} {'max, мс':>10} {'нс/N':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in report.rows:
        lines.append(
            f"{row.shape:<10} {row.n:>8} {row.median_ms:>14.3f} "
            f"{row.min_us / 1000.0:>10.3f} {row.max_us / 1000.0:>10.3f} "
            f"{row.per_n_ns:>10.2f}"
        )
    lines.append("=" * 78)
    lines.append(
        "Інтерпретація: для алгоритму O(N) колонка 'нс/N' має лишатися"
    )
    lines.append(
        "приблизно константною (відхилення — це константа W·H у масках)."
    )
    return "\n".join(lines)
