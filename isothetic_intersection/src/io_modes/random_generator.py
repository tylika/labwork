"""Векторизована генерація випадкових ізотетичних прямокутників.

Використовує :mod:`numpy` для масової генерації за один виклик —
це дозволяє створити до 10⁴ прямокутників за десятки мілісекунд.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.core.geometry import (
    IsotheticPolygon,
    Point,
    Rectangle,
    make_cross_shape,
    make_double_notch_shape,
    make_l_shape,
    make_staircase_shape,
    make_t_shape,
    make_u_shape,
)

__all__ = [
    "generate_random_rectangles",
    "generate_cooperating_rectangles",
    "generate_random_isothetic_polygons",
    "generate_cooperating_polygons",
]


def generate_random_rectangles(
    count: int,
    canvas_width: int,
    canvas_height: int,
    min_size: int = 20,
    max_size: int = 200,
    seed: Optional[int] = None,
) -> List[Rectangle]:
    """Генерує ``count`` випадкових прямокутників в межах полотна.

    Parameters
    ----------
    count : int
        Кількість прямокутників (1..10⁴).
    canvas_width, canvas_height : int
        Розміри полотна у пікселях.
    min_size, max_size : int
        Мінімальна та максимальна довжина сторони.
    seed : Optional[int]
        Зерно для відтворюваності. ``None`` — випадково.

    Returns
    -------
    List[Rectangle]
        Список прямокутників із гарантовано ненульовою площею.

    Notes
    -----
    Складність генерації — O(count). Уся «важка» робота виконується
    у NumPy через векторизовані операції, тож при count=10⁴ це
    займає менше 10 мс на сучасному обладнанні.
    """

    if count <= 0:
        return []
    if min_size < 1:
        raise ValueError("min_size має бути ≥ 1")
    if max_size < min_size:
        raise ValueError("max_size має бути ≥ min_size")
    if canvas_width <= max_size or canvas_height <= max_size:
        # Зменшуємо максимальний розмір до полотна, щоб уникнути
        # виходу за межі.
        max_size = max(min_size, min(canvas_width, canvas_height) - 1)

    rng = np.random.default_rng(seed)

    widths = rng.integers(min_size, max_size + 1, size=count, dtype=np.int64)
    heights = rng.integers(min_size, max_size + 1, size=count, dtype=np.int64)

    # Верхні межі для верхнього лівого кута.
    x_max_origin = canvas_width - widths
    y_max_origin = canvas_height - heights
    # Гарантуємо, що x_max_origin/y_max_origin > 0.
    np.clip(x_max_origin, 1, None, out=x_max_origin)
    np.clip(y_max_origin, 1, None, out=y_max_origin)

    x_mins = (rng.random(count) * x_max_origin).astype(np.int64)
    y_mins = (rng.random(count) * y_max_origin).astype(np.int64)

    x_maxs = x_mins + widths
    y_maxs = y_mins + heights

    # Перетворюємо у список об'єктів Rectangle.
    # Один спокійний цикл — O(count) — інші частини теж лінійні.
    rects: List[Rectangle] = [
        Rectangle(
            x_min=float(x_mins[i]),
            y_min=float(y_mins[i]),
            x_max=float(x_maxs[i]),
            y_max=float(y_maxs[i]),
        )
        for i in range(count)
    ]
    return rects


def generate_cooperating_rectangles(
    count: int,
    canvas_width: int = 960,
    canvas_height: int = 800,
    core_padding: int = 20,
    seed: Optional[int] = None,
) -> List[Rectangle]:
    """Генерує ``count`` прямокутників, що мають спільний внутрішній квадрат.

    Використовується у бенчмарках і perf-тестах, щоб уникнути ранніх
    виходів із головного алгоритму (порожній перетин на 2-3 ітерації).
    Кожен прямокутник гарантовано містить «ядро» в центрі полотна,
    тож алгоритм виконує всі ``count`` ітерацій.

    Parameters
    ----------
    count : int
        Кількість прямокутників.
    canvas_width, canvas_height : int
        Розміри полотна.
    core_padding : int
        Розмір «безпечної зони» від центру полотна, у якій лежить ядро.
    seed : Optional[int]
        Зерно для відтворюваності.
    """

    if count <= 0:
        return []

    rng = np.random.default_rng(seed)
    cx, cy = canvas_width // 2, canvas_height // 2
    # «Ядро», яке всі прямокутники мають покривати.
    core_x0, core_y0 = cx - core_padding, cy - core_padding
    core_x1, core_y1 = cx + core_padding, cy + core_padding

    # Випадкове «розширення» кожної сторони назовні від ядра.
    left_pad = rng.integers(1, core_x0, size=count, dtype=np.int64)
    right_pad = rng.integers(1, canvas_width - core_x1, size=count, dtype=np.int64)
    top_pad = rng.integers(1, core_y0, size=count, dtype=np.int64)
    bot_pad = rng.integers(1, canvas_height - core_y1, size=count, dtype=np.int64)

    x_mins = core_x0 - left_pad
    x_maxs = core_x1 + right_pad
    y_mins = core_y0 - top_pad
    y_maxs = core_y1 + bot_pad

    return [
        Rectangle(
            x_min=float(x_mins[i]),
            y_min=float(y_mins[i]),
            x_max=float(x_maxs[i]),
            y_max=float(y_maxs[i]),
        )
        for i in range(count)
    ]


# ---------------------------------------------------------------------------
# Генератори ізотетичних многокутників (для розширеного алгоритму)
# ---------------------------------------------------------------------------


def generate_random_isothetic_polygons(
    count: int,
    canvas_width: int = 960,
    canvas_height: int = 800,
    complexity: int = 6,
    seed: Optional[int] = None,
) -> List[IsotheticPolygon]:
    """Генерує ``count`` випадкових ізотетичних многокутників.

    Кількість вершин кожного многокутника визначається параметром
    ``complexity`` (мінімум 4, має бути парним). Для ``complexity==4``
    отримуємо прямокутник, для 6 — L-форму, для 8 — U- або T-форму.

    Алгоритм: для кожного многокутника обираємо випадковий тип
    (rectangle, L, U, T) у межах допустимої складності, а потім
    випадково розміщуємо його на полотні.
    """

    if count <= 0:
        return []
    if complexity < 4 or complexity % 2 != 0:
        raise ValueError("complexity має бути парним і >= 4")

    rng = np.random.default_rng(seed)
    polygons: List[IsotheticPolygon] = []

    # Допустимі форми за рівнем складності.
    shape_choices: List[str] = ["rect"]
    if complexity >= 6:
        shape_choices.append("L")
    if complexity >= 8:
        shape_choices.extend(["U", "T"])
    if complexity >= 10:
        shape_choices.append("double_notch")
    if complexity >= 12:
        shape_choices.extend(["cross", "staircase"])

    for _ in range(count):
        shape = shape_choices[int(rng.integers(0, len(shape_choices)))]

        w = int(rng.integers(80, 240))
        h = int(rng.integers(80, 240))
        # Гарантуємо, що многокутник поміститься на полотно.
        x = int(rng.integers(0, max(1, canvas_width - w)))
        y = int(rng.integers(0, max(1, canvas_height - h)))

        if shape == "rect":
            polygons.append(
                IsotheticPolygon.from_rectangle(
                    Rectangle(float(x), float(y), float(x + w), float(y + h))
                )
            )
        elif shape == "L":
            cut_w = int(rng.integers(w // 4, max(w // 4 + 1, w // 2)))
            cut_h = int(rng.integers(h // 4, max(h // 4 + 1, h // 2)))
            polygons.append(make_l_shape(x, y, w, h, cut_w, cut_h))
        elif shape == "U":
            notch_w = int(rng.integers(w // 5, max(w // 5 + 1, w // 2)))
            notch_h = int(rng.integers(h // 5, max(h // 5 + 1, 2 * h // 3)))
            polygons.append(make_u_shape(x, y, w, h, notch_w, notch_h))
        elif shape == "T":
            stem_w = int(rng.integers(w // 5, max(w // 5 + 1, w // 2)))
            top_h = int(rng.integers(h // 5, max(h // 5 + 1, h // 2)))
            polygons.append(make_t_shape(x, y, w, h, stem_w, top_h))
        elif shape == "double_notch":
            # Кожен виріз не ширший за w/4, щоб лишилось місце на
            # «перетинку» між ними та бокові проміжки.
            notch_w = max(8, int(rng.integers(w // 8, max(w // 8 + 1, w // 4))))
            notch_h = max(8, int(rng.integers(h // 5, max(h // 5 + 1, h // 2))))
            try:
                polygons.append(
                    make_double_notch_shape(x, y, w, h, notch_w, notch_h)
                )
            except ValueError:
                polygons.append(
                    IsotheticPolygon.from_rectangle(
                        Rectangle(float(x), float(y),
                                  float(x + w), float(y + h))
                    )
                )
        elif shape == "cross":
            arm_w = max(20, int(rng.integers(w // 4, max(w // 4 + 1, w // 2))))
            arm_h = max(20, int(rng.integers(h // 4, max(h // 4 + 1, h // 2))))
            polygons.append(make_cross_shape(x, y, w, h, arm_w, arm_h))
        else:  # staircase
            # Підбираємо w,h кратні n_steps=5, аби сходинки були рівні.
            n_steps = 5
            w_stair = (w // n_steps) * n_steps or n_steps
            h_stair = (h // n_steps) * n_steps or n_steps
            polygons.append(
                make_staircase_shape(x, y, w_stair, h_stair, n_steps=n_steps)
            )

    return polygons


def generate_cooperating_polygons(
    count: int,
    canvas_width: int = 960,
    canvas_height: int = 800,
    core_padding: int = 20,
    seed: Optional[int] = None,
) -> List[IsotheticPolygon]:
    """Генерує ``count`` ізотетичних многокутників із гарантованим спільним
    непорожнім перетином у центрі полотна.

    Кожен многокутник містить центральне «ядро» площею
    ``(2·core_padding)²``. Це використовується для бенчмарків і
    демонстрації, де потрібно показати, що результат непорожній.
    """

    if count <= 0:
        return []

    rng = np.random.default_rng(seed)
    cx, cy = canvas_width // 2, canvas_height // 2
    core_x0, core_y0 = cx - core_padding, cy - core_padding
    core_x1, core_y1 = cx + core_padding, cy + core_padding

    polygons: List[IsotheticPolygon] = []
    # У режимі «гарантованого ядра» T-форма виключена: її «стійка»
    # центрована на bbox многокутника, а bbox у нас несиметричний
    # відносно ядра — отже стійка не завжди накриває ядро. Залишаємо
    # rect/L/U-форми, всі вони можуть бути «обкатані» навколо ядра.
    shape_cycle = ["rect", "L", "U"]

    for i in range(count):
        # Випадково розширюємо bounding-box навколо ядра.
        left_pad = int(rng.integers(20, max(21, core_x0)))
        right_pad = int(rng.integers(20, max(21, canvas_width - core_x1)))
        top_pad = int(rng.integers(20, max(21, core_y0)))
        bot_pad = int(rng.integers(20, max(21, canvas_height - core_y1)))

        x = core_x0 - left_pad
        y = core_y0 - top_pad
        w = (core_x1 + right_pad) - x
        h = (core_y1 + bot_pad) - y

        shape = shape_cycle[i % len(shape_cycle)]
        # Вирізи мають **не** зачіпати центральне ядро — тому обмежуємо
        # їх максимально безпечним розміром (на 5 пікселів від ядра).
        max_cut_w = min(left_pad - 5, right_pad - 5)
        max_cut_h = min(top_pad - 5, bot_pad - 5)

        if shape == "rect" or max_cut_w < 4 or max_cut_h < 4:
            polygons.append(
                IsotheticPolygon.from_rectangle(
                    Rectangle(float(x), float(y), float(x + w), float(y + h))
                )
            )
        elif shape == "L":
            cut_w = int(rng.integers(2, max_cut_w))
            cut_h = int(rng.integers(2, max_cut_h))
            polygons.append(make_l_shape(x, y, w, h, cut_w, cut_h))
        else:  # U
            # Виріз повинен бути повністю над ядром і не зачіпати його
            # за x. Безпечні межі: notch_x ∈ [stem_left .. stem_right],
            # де stem_* — допустимі позиції лівої межі вирізу. Через
            # make_u_shape виріз центрується на bbox, тому достатньо,
            # щоб ширина вирізу не перетинала ядро.
            notch_w_max = min(left_pad * 2 - 10, right_pad * 2 - 10,
                              max_cut_w * 2)
            notch_w_max = max(4, notch_w_max)
            notch_w = int(rng.integers(2, max(3, notch_w_max)))
            notch_h = int(rng.integers(2, max(3, max_cut_h)))
            polygons.append(make_u_shape(x, y, w, h, notch_w, notch_h))

    return polygons
