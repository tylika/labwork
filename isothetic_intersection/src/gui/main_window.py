"""Головне вікно додатку.

Зв'язує :class:`CanvasWidget` (полотно) із :class:`ControlPanel`
(права бічна панель), реалізує статус-бар і координує режими вводу.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from src.core.geometry import IsotheticPolygon, Rectangle
from src.core.intersection import intersect_rectangles_linear
from src.core.polygon_intersection import (
    intersect_polygons_linear,
    perimeter_of_polygon_intersection,
)
from src.gui.canvas_widget import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    CanvasWidget,
    DrawingMode,
)
from src.gui.control_panel import (
    ControlPanel,
    InputMode,
    ShapeType,
    StatisticsSnapshot,
)
from src.gui.qt_compat import QtCore, QtWidgets
from src.gui.styles import MAIN_STYLE
from src.io_modes.manual_input import ManualInputController
from src.io_modes.presets import PRESETS
from src.io_modes.random_generator import (
    generate_random_isothetic_polygons,
    generate_random_rectangles,
)
from src.utils.benchmark import run_benchmark, format_benchmark_report
from src.utils.logger import get_logger

__all__ = ["MainWindow"]


class MainWindow(QtWidgets.QMainWindow):
    """Головне вікно лабораторної роботи."""

    WINDOW_TITLE: str = "Перетин m ізотетичних многокутників — O(N)"
    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 800

    def __init__(self) -> None:
        super().__init__()
        self._logger = get_logger("main_window")
        self.setWindowTitle(self.WINDOW_TITLE)
        self.resize(self.WINDOW_WIDTH, self.WINDOW_HEIGHT)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(MAIN_STYLE)

        # Основні віджети.
        self.canvas = CanvasWidget()
        self.control_panel = ControlPanel()

        self._manual_controller = ManualInputController(
            canvas=self.canvas,
            limit=ControlPanel.MAX_MANUAL_RECTS,
            on_limit_reached=self._show_manual_limit_warning,
        )

        self._build_layout()
        self._wire_signals()

        # Статус-бар.
        self._status_label = QtWidgets.QLabel("Готово")
        self.statusBar().addWidget(self._status_label, 1)
        self._update_status()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        central = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Полотно — у скрол-зоні, щоб адаптуватися при ресайзі.
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(False)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll.setWidget(self.canvas)
        scroll.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        scroll.setMinimumWidth(int(self.WINDOW_WIDTH * 0.75))

        layout.addWidget(scroll, 3)  # ≈ 75%
        layout.addWidget(self.control_panel, 1)  # ≈ 25%
        self.setCentralWidget(central)

    def _wire_signals(self) -> None:
        self.control_panel.mode_changed.connect(self._on_mode_changed)
        self.control_panel.shape_type_changed.connect(self._on_shape_changed)
        self.control_panel.generate_requested.connect(self._on_generate)
        self.control_panel.compute_requested.connect(self._on_compute)
        self.control_panel.clear_requested.connect(self._on_clear)
        self.control_panel.benchmark_requested.connect(self._on_benchmark)
        self.control_panel.preset_requested.connect(self._on_preset)
        self.canvas.rectangle_added.connect(self._on_rectangle_added)
        self.canvas.canvas_cleared.connect(self._update_status)

    # ------------------------------------------------------------------
    # Обробка подій
    # ------------------------------------------------------------------

    def _on_mode_changed(self, mode: str) -> None:
        manual = mode == InputMode.MANUAL
        self.canvas.set_manual_mode_enabled(manual)
        self._manual_controller.set_enabled(manual)
        if manual:
            self._sync_drawing_mode()
        else:
            # Очищаємо полотно при переході на рандомізацію — щоб
            # випадково не змішати з ручними фігурами.
            self.canvas.clear()
        self._update_status()

    def _sync_drawing_mode(self) -> None:
        """Синхронізує інструмент малювання з вибраним типом фігур."""

        shape_type = self.control_panel.current_shape_type()
        if shape_type == ShapeType.RECTANGLES:
            self.canvas.set_drawing_mode(DrawingMode.RECTANGLE)
        else:
            self.canvas.set_drawing_mode(DrawingMode.POLYGON)

    def _on_shape_changed(self, _shape: str) -> None:
        # Зміна типу фігур скидає попередній зміст полотна, щоб
        # уникнути несумісних об'єктів (прямокутники vs многокутники).
        self.canvas.clear()
        self._refresh_stats(
            elapsed_ms=0.0, intersection=None, perimeter=0.0, decomp_count=0
        )
        if self.control_panel.current_mode() == InputMode.MANUAL:
            self._sync_drawing_mode()
        self._update_status()

    def _on_generate(self, count: int) -> None:
        start = time.perf_counter()
        shape_type = self.control_panel.current_shape_type()
        if shape_type == ShapeType.RECTANGLES:
            rects = generate_random_rectangles(
                count=count,
                canvas_width=CANVAS_WIDTH,
                canvas_height=CANVAS_HEIGHT,
                min_size=20,
                max_size=200,
            )
            self.canvas.set_rectangles(rects)
            label = "прямокутників"
        else:
            complexity = 8 if shape_type == ShapeType.L_U_SHAPES else 12
            polygons = generate_random_isothetic_polygons(
                count=count,
                canvas_width=CANVAS_WIDTH,
                canvas_height=CANVAS_HEIGHT,
                complexity=complexity,
            )
            self.canvas.set_polygons(polygons)
            label = "многокутників"
        elapsed_ms = (time.perf_counter() - start) * 1000
        self._logger.info("Згенеровано %d %s за %.2f мс", count, label, elapsed_ms)
        self._update_status(extra=f"Генерація: {elapsed_ms:.2f} мс")
        self._refresh_stats(
            elapsed_ms=elapsed_ms, intersection=None, perimeter=0.0,
            decomp_count=0,
        )

    def _on_compute(self) -> None:
        shape_type = self.control_panel.current_shape_type()
        # Прямокутникова гілка — лише якщо вибрано саме «Прямокутники».
        # У ручному режимі з типом «L-/U-форми» полотно тримає
        # многокутники, тож виклик іде на полігонний шлях.
        if shape_type == ShapeType.RECTANGLES:
            self._compute_rectangles()
        else:
            self._compute_polygons()

    def _compute_rectangles(self) -> None:
        rects = self.canvas.rectangles()
        if not rects:
            self._show_info("Спочатку додайте принаймні один прямокутник.")
            return
        start = time.perf_counter()
        result: Optional[Rectangle] = intersect_rectangles_linear(rects)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.canvas.set_intersection(result)
        perimeter = (
            2 * (result.width() + result.height()) if result is not None else 0.0
        )
        decomp = 1 if result is not None else 0
        self._refresh_stats(
            elapsed_ms=elapsed_ms, intersection=result,
            perimeter=perimeter, decomp_count=decomp,
        )
        if result is None:
            self._update_status(extra=f"Перетин порожній · {elapsed_ms:.3f} мс")
        else:
            self._update_status(
                extra=f"Перетин: {result.area():.1f} пкс² · {elapsed_ms:.3f} мс"
            )

    def _compute_polygons(self) -> None:
        polygons = self.canvas.polygons()
        if not polygons:
            self._show_info("Спочатку згенеруйте принаймні один многокутник.")
            return
        start = time.perf_counter()
        rects = intersect_polygons_linear(polygons)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.canvas.set_intersection_rects(rects)
        area = sum(r.area() for r in rects)
        perimeter = perimeter_of_polygon_intersection(polygons)
        self._refresh_stats(
            elapsed_ms=elapsed_ms,
            intersection=None,
            perimeter=perimeter,
            decomp_count=len(rects),
            area_override=area,
        )
        if not rects:
            self._update_status(extra=f"Перетин порожній · {elapsed_ms:.3f} мс")
        else:
            self._update_status(
                extra=f"Перетин: {area:.1f} пкс² ({len(rects)} прямокутн.) · "
                f"{elapsed_ms:.3f} мс"
            )

    def _on_clear(self) -> None:
        self.canvas.clear()
        self._manual_controller.reset_counter()
        self._refresh_stats(
            elapsed_ms=0.0, intersection=None, perimeter=0.0, decomp_count=0
        )
        self._update_status(extra="Полотно очищено")

    def _on_benchmark(self) -> None:
        self._update_status(extra="Запуск бенчмарку…")
        QtWidgets.QApplication.processEvents()
        report = run_benchmark([100, 500, 1000, 5000, 10000])
        text = format_benchmark_report(report)
        self._logger.info("\n%s", text)

        # --- Збереження результатів для звіту -------------------------
        output_dir = Path("benchmark_results")
        output_dir.mkdir(exist_ok=True)
        txt_path = output_dir / "benchmark.txt"
        csv_path = output_dir / "benchmark.csv"
        png_path = output_dir / "benchmark.png"
        txt_path.write_text(text, encoding="utf-8")
        report.to_csv(csv_path)
        plot_saved = False
        try:
            report.save_plot(png_path)
            plot_saved = True
        except ImportError:
            self._logger.warning(
                "matplotlib не встановлений — пропускаю PNG-графік"
            )
        text += f"\n\nРезультати збережено в {output_dir.absolute()}"
        if not plot_saved:
            text += (
                "\n(PNG-графік не створено — встановіть matplotlib "
                "командою `pip install matplotlib`)"
            )

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Результат бенчмарку")
        dialog.resize(720, 460)
        layout = QtWidgets.QVBoxLayout(dialog)
        text_edit = QtWidgets.QPlainTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setPlainText(text)
        font = text_edit.font()
        font.setFamily("Consolas")
        font.setStyleHint(font.StyleHint.Monospace)
        text_edit.setFont(font)
        layout.addWidget(text_edit)
        button = QtWidgets.QPushButton("Закрити")
        button.clicked.connect(dialog.accept)
        layout.addWidget(button, alignment=QtCore.Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _on_preset(self, key: str) -> None:
        if not key or key not in PRESETS:
            return
        polygons = PRESETS[key]()
        # Пресети — це многокутникові сцени, тож примусово
        # перемикаємось у режим рандомізації з L/U-формами, щоб
        # UI відповідав даним на полотні.
        self.canvas.clear()
        self.canvas.set_polygons(polygons)
        self._refresh_stats(
            elapsed_ms=0.0, intersection=None, perimeter=0.0, decomp_count=0
        )
        self._update_status(extra=f"Завантажено пресет: {key}")
        self._logger.info("Завантажено пресет %s (%d фігур)", key, len(polygons))

    def _on_rectangle_added(self, _rect: Rectangle) -> None:
        self._refresh_stats(
            elapsed_ms=0.0, intersection=None, perimeter=0.0, decomp_count=0
        )
        self._update_status()

    # ------------------------------------------------------------------
    # Допоміжне
    # ------------------------------------------------------------------

    def _refresh_stats(
        self,
        elapsed_ms: float,
        intersection: Optional[Rectangle],
        perimeter: float = 0.0,
        decomp_count: int = 0,
        area_override: Optional[float] = None,
    ) -> None:
        if area_override is not None:
            area = area_override
        elif intersection is not None:
            area = intersection.area()
        else:
            area = 0.0
        snap = StatisticsSnapshot(
            rectangle_count=self.canvas.total_shape_count(),
            elapsed_ms=elapsed_ms,
            intersection_area=area,
            intersection_perimeter=perimeter,
            intersection_rect_count=decomp_count,
        )
        self.control_panel.update_statistics(snap)

    def _update_status(self, extra: Optional[str] = None) -> None:
        count = self.canvas.total_shape_count()
        text = f"Фігур: {count}"
        if extra:
            text += f"  ·  {extra}"
        self._status_label.setText(text)

    def _show_info(self, message: str) -> None:
        QtWidgets.QMessageBox.information(self, "Інформація", message)

    def _show_manual_limit_warning(self) -> None:
        QtWidgets.QMessageBox.warning(
            self,
            "Досягнуто ліміт",
            f"У ручному режимі дозволено до {ControlPanel.MAX_MANUAL_RECTS} "
            "прямокутників. Для більших обсягів використовуйте режим "
            "рандомізації.",
        )
