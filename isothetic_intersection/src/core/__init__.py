"""Геометричне ядро: примітиви, алгоритми перетину, sweep-line."""

from src.core.geometry import Point, Rectangle, IsotheticPolygon
from src.core.intersection import (
    intersect_rectangles_linear,
    intersect_isothetic_polygons,
)

__all__ = [
    "Point",
    "Rectangle",
    "IsotheticPolygon",
    "intersect_rectangles_linear",
    "intersect_isothetic_polygons",
]
