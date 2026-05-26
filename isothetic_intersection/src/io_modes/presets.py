"""Заздалегідь визначені сцени для скріншотів і демонстрації.

Кожна функція повертає список :class:`IsotheticPolygon`, який можна
відразу передати у :func:`intersect_polygons_linear` або
:meth:`CanvasWidget.set_polygons`.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from src.core.geometry import (
    IsotheticPolygon,
    Rectangle,
    make_cross_shape,
    make_l_shape,
    make_t_shape,
    make_u_shape,
)

__all__ = [
    "preset_two_l_shapes",
    "preset_u_and_rect",
    "preset_three_t_with_core",
    "preset_cross_and_rect",
    "PRESETS",
]


def preset_two_l_shapes() -> List[IsotheticPolygon]:
    """Дві L-форми з перекритими кутами — неопуклий перетин."""

    return [
        make_l_shape(150, 200, 350, 350, 180, 180),
        # Друга L-форма зміщена; параметри підібрані так, щоб
        # перетин включав і «вертикальну», і «горизонтальну» полицю.
        make_l_shape(280, 150, 350, 350, 180, 180),
    ]


def preset_u_and_rect() -> List[IsotheticPolygon]:
    """U-форма + прямокутник, що закриває «впадину»."""

    return [
        make_u_shape(200, 200, 400, 350, 150, 200),
        IsotheticPolygon.from_rectangle(Rectangle(250, 350, 600, 500)),
    ]


def preset_three_t_with_core() -> List[IsotheticPolygon]:
    """Три T-форми з гарантованим спільним перетином у центральній стійці."""

    return [
        make_t_shape(150, 150, 500, 400, 100, 100),
        make_t_shape(180, 180, 500, 400, 100, 100),
        make_t_shape(160, 170, 500, 400, 100, 100),
    ]


def preset_cross_and_rect() -> List[IsotheticPolygon]:
    """Хрест (12 вершин) + великий прямокутник, що покриває центр."""

    return [
        make_cross_shape(200, 150, 500, 500, 150, 150),
        IsotheticPolygon.from_rectangle(Rectangle(250, 200, 700, 650)),
    ]


# Реєстр пресетів — використовується GUI для випадаючого списку.
PRESETS: Dict[str, Callable[[], List[IsotheticPolygon]]] = {
    "two_l": preset_two_l_shapes,
    "u_rect": preset_u_and_rect,
    "three_t": preset_three_t_with_core,
    "cross_rect": preset_cross_and_rect,
}
