"""Полотно для відображення ізотетичних прямокутників.

Віджет малює:

* координатну сітку (крок 50 пікселів);
* список прямокутників напівпрозорим заливанням (HSV-кольори);
* підсвічений перетин (червоний).

Обробляє події миші для режиму ручного вводу — лівий клік + drag
утворює прямокутник.
"""

from __future__ import annotations

import colorsys
from typing import List, Optional, Sequence

from src.core.geometry import IsotheticPolygon, Point, Rectangle
from src.gui.qt_compat import QtCore, QtGui, QtWidgets, Signal
from src.gui.styles import PALETTE

__all__ = ["CanvasWidget", "DrawingMode"]


# Розмір полотна — фіксований, як зазначено в постановці.
CANVAS_WIDTH: int = 960
CANVAS_HEIGHT: int = 800
GRID_STEP: int = 50


class DrawingMode:
    """Інструмент малювання в ручному режимі."""

    RECTANGLE = "rectangle"
    POLYGON = "polygon"


# Локальний епсилон для порівняння координат у режимі ручного вводу
# (екранні координати — цілі, тож запас можна тримати щедрим).
_EPS_GEOM: float = 0.5


class CanvasWidget(QtWidgets.QWidget):
    """Полотно для відображення геометрії.

    Сигнали
    -------
    rectangle_added : Signal(Rectangle)
        Випускається після успішного створення прямокутника користувачем
        у режимі ручного вводу.
    canvas_cleared : Signal()
        Випускається після виклику :meth:`clear`.
    """

    rectangle_added = Signal(object)
    polygon_added = Signal(object)
    canvas_cleared = Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(CANVAS_WIDTH, CANVAS_HEIGHT)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(self.backgroundRole(), QtGui.QColor("#FFFFFF"))
        self.setPalette(palette)

        # Стан полотна.
        self._rectangles: List[Rectangle] = []
        self._polygons: List[IsotheticPolygon] = []
        self._intersection: Optional[Rectangle] = None
        self._intersection_rects: List[Rectangle] = []
        self._drag_origin: Optional[QtCore.QPoint] = None
        self._drag_current: Optional[QtCore.QPoint] = None
        self._manual_mode: bool = True
        # Інструмент малювання та стан клік-по-клік многокутника.
        self._drawing_mode: str = DrawingMode.RECTANGLE
        self._polygon_vertices: List[Point] = []
        self._polygon_cursor: Optional[QtCore.QPoint] = None
        self._snap_close_distance: int = 10

        # Полісі фокусу — щоб віджет ловив події миші та Esc.
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # Публічний API
    # ------------------------------------------------------------------

    def set_manual_mode_enabled(self, enabled: bool) -> None:
        """Вмикає/вимикає реакцію на події миші."""

        self._manual_mode = enabled
        self.setCursor(
            QtCore.Qt.CursorShape.CrossCursor
            if enabled
            else QtCore.Qt.CursorShape.ArrowCursor
        )

    def set_drawing_mode(self, mode: str) -> None:
        """Перемикає інструмент малювання (rectangle / polygon)."""

        if mode not in (DrawingMode.RECTANGLE, DrawingMode.POLYGON):
            raise ValueError(f"Невідомий режим малювання: {mode}")
        self._drawing_mode = mode
        # Будь-який недомальований многокутник скидаємо.
        self._reset_polygon_state()
        self.update()

    def drawing_mode(self) -> str:
        return self._drawing_mode

    def cancel_polygon(self) -> None:
        """Скасовує поточний (недомальований) многокутник."""

        self._reset_polygon_state()
        self.update()

    def add_polygon(self, polygon: IsotheticPolygon) -> None:
        self._polygons.append(polygon)
        self.update()

    def add_rectangle(self, rect: Rectangle) -> None:
        """Додає прямокутник на полотно."""

        self._rectangles.append(rect)
        self.update()

    def set_rectangles(self, rects: List[Rectangle]) -> None:
        """Замінює список прямокутників (для режиму рандомізації)."""

        self._rectangles = list(rects)
        self._polygons = []
        self._intersection = None
        self._intersection_rects = []
        self.update()

    def set_polygons(self, polygons: Sequence[IsotheticPolygon]) -> None:
        """Замінює список ізотетичних многокутників.

        Многокутники малюються поверх прямокутників. Для коректного
        зіставлення з режимом «прямокутники» при виклику цієї функції
        ``self._rectangles`` теж очищується.
        """

        self._polygons = list(polygons)
        self._rectangles = []
        self._intersection = None
        self._intersection_rects = []
        self.update()

    def rectangles(self) -> List[Rectangle]:
        """Поточний список прямокутників."""

        return list(self._rectangles)

    def polygons(self) -> List[IsotheticPolygon]:
        """Поточний список многокутників."""

        return list(self._polygons)

    def set_intersection(self, rect: Optional[Rectangle]) -> None:
        """Встановлює підсвічений перетин (один прямокутник)."""

        self._intersection = rect
        self._intersection_rects = []
        self.update()

    def set_intersection_rects(self, rects: Sequence[Rectangle]) -> None:
        """Встановлює перетин у вигляді списку прямокутників.

        Використовується для перетину многокутників, який у загальному
        випадку — неопукла фігура з кількох прямокутних компонент.
        """

        self._intersection = None
        self._intersection_rects = list(rects)
        self.update()

    def clear(self) -> None:
        """Очищає полотно повністю."""

        self._rectangles.clear()
        self._polygons.clear()
        self._intersection = None
        self._intersection_rects = []
        self._drag_origin = None
        self._drag_current = None
        self.update()
        self.canvas_cleared.emit()

    # ------------------------------------------------------------------
    # Події миші
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if not self._manual_mode:
            return
        if self._drawing_mode == DrawingMode.RECTANGLE:
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self._drag_origin = event.position().toPoint()
                self._drag_current = self._drag_origin
                self.update()
            return

        # DrawingMode.POLYGON
        point = event.position().toPoint()
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self._try_close_polygon()
            return
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        if self._polygon_vertices:
            last = self._polygon_vertices[-1]
            dx = abs(point.x() - last.x)
            dy = abs(point.y() - last.y)
            # Примусова ортогональність: рухаємось по тій осі, де
            # зміщення більше.
            if dx > dy:
                new_point = Point(float(point.x()), last.y)
            else:
                new_point = Point(last.x, float(point.y()))
            # Замикаємо, якщо нова вершина потрапила «у початок».
            if len(self._polygon_vertices) >= 3:
                start = self._polygon_vertices[0]
                if (abs(new_point.x - start.x) + abs(new_point.y - start.y)
                        < self._snap_close_distance):
                    self._try_close_polygon()
                    return
        else:
            new_point = Point(float(point.x()), float(point.y()))

        # Не додаємо дегенеровані ребра (нульової довжини).
        if (self._polygon_vertices
                and new_point.x == self._polygon_vertices[-1].x
                and new_point.y == self._polygon_vertices[-1].y):
            return

        self._polygon_vertices.append(new_point)
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if not self._manual_mode:
            return
        if self._drawing_mode == DrawingMode.RECTANGLE:
            if self._drag_origin is None:
                return
            self._drag_current = event.position().toPoint()
            self.update()
            return
        # POLYGON — оновлюємо позицію для гумової нитки.
        self._polygon_cursor = event.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if not self._manual_mode:
            return
        if self._drawing_mode != DrawingMode.RECTANGLE:
            return
        if self._drag_origin is None:
            return
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            end = event.position().toPoint()
            rect = Rectangle.from_corners(
                self._drag_origin.x(),
                self._drag_origin.y(),
                end.x(),
                end.y(),
            )
            self._drag_origin = None
            self._drag_current = None
            # Ігноруємо «нульові» прямокутники від випадкових кліків.
            if not rect.is_empty():
                self._rectangles.append(rect)
                self.rectangle_added.emit(rect)
            self.update()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        if event.key() == QtCore.Qt.Key.Key_Escape:
            self.cancel_polygon()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Замикання многокутника
    # ------------------------------------------------------------------

    def _try_close_polygon(self) -> None:
        if len(self._polygon_vertices) < 3:
            return

        vertices_final = list(self._polygon_vertices)
        last = vertices_final[-1]
        first = vertices_final[0]
        # Замикаюче ребро має бути ортогональним; якщо ні — додаємо
        # коригувальну вершину так, щоб альтернація H/V зберігалась.
        if last.x != first.x and last.y != first.y:
            prev = vertices_final[-2]
            if abs(prev.x - last.x) < _EPS_GEOM:
                # Передостаннє ребро вертикальне → корекційне горизонтальне.
                vertices_final.append(Point(first.x, last.y))
            else:
                vertices_final.append(Point(last.x, first.y))

        # Ізотетичний многокутник завжди має парну кількість вершин.
        if len(vertices_final) % 2 != 0:
            self._reset_polygon_state()
            return

        try:
            poly = IsotheticPolygon(vertices_final)
        except ValueError:
            self._reset_polygon_state()
            return

        self._polygons.append(poly)
        self.polygon_added.emit(poly)
        self._reset_polygon_state()
        self.update()

    def _reset_polygon_state(self) -> None:
        self._polygon_vertices = []
        self._polygon_cursor = None

    # ------------------------------------------------------------------
    # Малювання
    # ------------------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        try:
            self._draw_background(painter)
            self._draw_grid(painter)
            self._draw_rectangles(painter)
            self._draw_polygons(painter)
            self._draw_intersection(painter)
            self._draw_intersection_rects(painter)
            self._draw_drag_preview(painter)
            self._draw_polygon_preview(painter)
        finally:
            painter.end()

    # ---- Допоміжні методи малювання -----------------------------------

    def _draw_background(self, painter: QtGui.QPainter) -> None:
        painter.fillRect(self.rect(), QtGui.QColor("#FFFFFF"))

    def _draw_grid(self, painter: QtGui.QPainter) -> None:
        pen = QtGui.QPen(QtGui.QColor(PALETTE.grid))
        pen.setWidth(1)
        painter.setPen(pen)
        for x in range(0, CANVAS_WIDTH + 1, GRID_STEP):
            painter.drawLine(x, 0, x, CANVAS_HEIGHT)
        for y in range(0, CANVAS_HEIGHT + 1, GRID_STEP):
            painter.drawLine(0, y, CANVAS_WIDTH, y)

    def _draw_rectangles(self, painter: QtGui.QPainter) -> None:
        total = len(self._rectangles)
        if total == 0:
            return
        for i, rect in enumerate(self._rectangles):
            hue = (i * 0.6180339887) % 1.0  # «золотий кут» — гарне розкидання
            r, g, b = colorsys.hsv_to_rgb(hue, 0.55, 0.95)
            color = QtGui.QColor(int(r * 255), int(g * 255), int(b * 255), 80)
            border = QtGui.QColor(int(r * 255), int(g * 255), int(b * 255), 220)
            painter.setBrush(QtGui.QBrush(color))
            pen = QtGui.QPen(border)
            pen.setWidth(1)
            painter.setPen(pen)
            painter.drawRect(self._to_qrect(rect))

    def _draw_polygons(self, painter: QtGui.QPainter) -> None:
        total = len(self._polygons)
        if total == 0:
            return
        for i, poly in enumerate(self._polygons):
            hue = (i * 0.6180339887) % 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, 0.55, 0.95)
            fill_color = QtGui.QColor(int(r * 255), int(g * 255), int(b * 255), 80)
            border_color = QtGui.QColor(int(r * 255), int(g * 255), int(b * 255), 220)
            painter.setBrush(QtGui.QBrush(fill_color))
            pen = QtGui.QPen(border_color)
            pen.setWidth(1)
            painter.setPen(pen)
            painter.drawPath(self._to_path(poly))

    def _draw_intersection(self, painter: QtGui.QPainter) -> None:
        if self._intersection is None:
            return
        fill = QtGui.QColor(PALETTE.intersection)
        fill.setAlpha(140)
        painter.setBrush(QtGui.QBrush(fill))
        pen = QtGui.QPen(QtGui.QColor(PALETTE.intersection))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRect(self._to_qrect(self._intersection))

    def _draw_intersection_rects(self, painter: QtGui.QPainter) -> None:
        if not self._intersection_rects:
            return
        # Об'єднання намальованих прямокутників — це той самий перетин,
        # але без видимих внутрішніх ребер між суміжними смугами:
        # малюємо заливку без обводки, а потім зовнішній контур одним
        # обходом через QPainterPath (Qt сам поєднає суміжні
        # прямокутники).
        fill = QtGui.QColor(PALETTE.intersection)
        fill.setAlpha(140)
        painter.setBrush(QtGui.QBrush(fill))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        path = QtGui.QPainterPath()
        for rect in self._intersection_rects:
            path.addRect(QtCore.QRectF(
                rect.x_min, rect.y_min,
                rect.x_max - rect.x_min, rect.y_max - rect.y_min,
            ))
        path = path.simplified()
        painter.drawPath(path)
        # Обводка зовнішнього контуру.
        outline = QtGui.QPen(QtGui.QColor(PALETTE.intersection))
        outline.setWidth(2)
        painter.setPen(outline)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _draw_polygon_preview(self, painter: QtGui.QPainter) -> None:
        if self._drawing_mode != DrawingMode.POLYGON:
            return
        if not self._polygon_vertices:
            # Підказка користувачу зверху полотна.
            hint_pen = QtGui.QPen(QtGui.QColor("#666666"))
            painter.setPen(hint_pen)
            font = painter.font()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(
                20, 25,
                "ЛКМ — додати вершину; ПКМ або клік біля старту — "
                "замкнути; Esc — скасувати.",
            )
            return

        accent = QtGui.QColor(PALETTE.accent)
        pts = self._polygon_vertices

        # Вже додані ребра.
        edge_pen = QtGui.QPen(accent)
        edge_pen.setWidth(2)
        painter.setPen(edge_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        for i in range(len(pts) - 1):
            painter.drawLine(
                int(pts[i].x), int(pts[i].y),
                int(pts[i + 1].x), int(pts[i + 1].y),
            )

        # Гумова нитка від останньої точки до курсора (ортогональна).
        if self._polygon_cursor is not None:
            last = pts[-1]
            cx, cy = self._polygon_cursor.x(), self._polygon_cursor.y()
            dx = abs(cx - last.x)
            dy = abs(cy - last.y)
            if dx > dy:
                end_x, end_y = cx, int(last.y)
            else:
                end_x, end_y = int(last.x), cy
            dash_pen = QtGui.QPen(accent)
            dash_pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            dash_pen.setWidth(1)
            painter.setPen(dash_pen)
            painter.drawLine(int(last.x), int(last.y), end_x, end_y)

        # Маркери вершин.
        painter.setBrush(QtGui.QBrush(accent))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        for p in pts:
            painter.drawEllipse(int(p.x) - 4, int(p.y) - 4, 8, 8)

        # Підсвітка стартової вершини, коли курсор близько (snap-close).
        if self._polygon_cursor is not None and len(pts) >= 3:
            start = pts[0]
            cx, cy = self._polygon_cursor.x(), self._polygon_cursor.y()
            if (abs(cx - start.x) + abs(cy - start.y)
                    < self._snap_close_distance):
                painter.setBrush(QtGui.QBrush(QtGui.QColor("#E53935")))
                painter.drawEllipse(int(start.x) - 7, int(start.y) - 7, 14, 14)

    def _draw_drag_preview(self, painter: QtGui.QPainter) -> None:
        if self._drag_origin is None or self._drag_current is None:
            return
        pen = QtGui.QPen(QtGui.QColor(PALETTE.accent))
        pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        x = min(self._drag_origin.x(), self._drag_current.x())
        y = min(self._drag_origin.y(), self._drag_current.y())
        w = abs(self._drag_origin.x() - self._drag_current.x())
        h = abs(self._drag_origin.y() - self._drag_current.y())
        painter.drawRect(x, y, w, h)

    @staticmethod
    def _to_qrect(rect: Rectangle) -> QtCore.QRect:
        return QtCore.QRect(
            int(rect.x_min),
            int(rect.y_min),
            int(rect.x_max - rect.x_min),
            int(rect.y_max - rect.y_min),
        )

    @staticmethod
    def _to_path(poly: IsotheticPolygon) -> QtGui.QPainterPath:
        """Будує замкнений QPainterPath по контуру многокутника."""

        path = QtGui.QPainterPath()
        pts = poly.vertices()
        if not pts:
            return path
        path.moveTo(pts[0].x, pts[0].y)
        for p in pts[1:]:
            path.lineTo(p.x, p.y)
        path.closeSubpath()
        return path

    # ------------------------------------------------------------------
    # Дані для обчислення статистики
    # ------------------------------------------------------------------

    def total_shape_count(self) -> int:
        """Кількість фігур на полотні (прямокутники + многокутники)."""

        return len(self._rectangles) + len(self._polygons)

    # ------------------------------------------------------------------
    # Властивості
    # ------------------------------------------------------------------

    @property
    def canvas_width(self) -> int:
        return CANVAS_WIDTH

    @property
    def canvas_height(self) -> int:
        return CANVAS_HEIGHT
