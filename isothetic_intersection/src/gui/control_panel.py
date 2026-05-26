"""Бічна панель керування (праворуч від полотна).

Містить:

* перемикач режиму вводу (ручний / рандомізація);
* поле кількості многокутників для рандомізації;
* кнопки керування: «Згенерувати», «Обчислити перетин», «Очистити»,
  «Бенчмарк»;
* блок статистики (кількість прямокутників, час, площа перетину).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.gui.qt_compat import QtCore, QtWidgets, Signal

__all__ = ["ControlPanel", "InputMode", "ShapeType", "StatisticsSnapshot"]


class InputMode:
    """Іменовані константи для режимів вводу."""

    MANUAL = "manual"
    RANDOM = "random"


class ShapeType:
    """Тип фігур, які генеруються та обробляються алгоритмом."""

    RECTANGLES = "rectangles"
    L_U_SHAPES = "l_u_shapes"
    COMPLEX = "complex"


@dataclass
class StatisticsSnapshot:
    """Знімок статистики для відображення на панелі."""

    rectangle_count: int = 0
    elapsed_ms: float = 0.0
    intersection_area: float = 0.0
    intersection_perimeter: float = 0.0
    intersection_rect_count: int = 0


class ControlPanel(QtWidgets.QWidget):
    """Бокова панель керування.

    Сигнали
    -------
    mode_changed : Signal(str)
        Випускається при перемиканні режиму вводу.
    generate_requested : Signal(int)
        Запит на генерацію N прямокутників.
    compute_requested : Signal()
        Запит на обчислення перетину.
    clear_requested : Signal()
        Запит на очищення полотна.
    benchmark_requested : Signal()
        Запит на запуск бенчмарку.
    """

    mode_changed = Signal(str)
    shape_type_changed = Signal(str)
    generate_requested = Signal(int)
    compute_requested = Signal()
    clear_requested = Signal()
    benchmark_requested = Signal()
    preset_requested = Signal(str)

    MAX_MANUAL_RECTS: int = 100
    MAX_RANDOM_RECTS: int = 10_000

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("ControlPanel")
        self.setFixedWidth(320)

        self._build_ui()
        self._wire_signals()
        self._on_mode_changed()

    # ------------------------------------------------------------------
    # Побудова UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # --- Заголовок: режим вводу ------------------------------------
        title = QtWidgets.QLabel("Режим вводу")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self.radio_manual = QtWidgets.QRadioButton("Ручний (до 100 точок)")
        self.radio_random = QtWidgets.QRadioButton("Рандомізація (до 10⁴ точок)")
        self.radio_manual.setChecked(True)
        layout.addWidget(self.radio_manual)
        layout.addWidget(self.radio_random)

        # --- Параметри для рандомізації --------------------------------
        random_title = QtWidgets.QLabel("Кількість многокутників")
        random_title.setObjectName("SectionTitle")
        layout.addWidget(random_title)

        self.spin_count = QtWidgets.QSpinBox()
        self.spin_count.setRange(1, self.MAX_RANDOM_RECTS)
        self.spin_count.setValue(100)
        self.spin_count.setSingleStep(10)
        layout.addWidget(self.spin_count)

        # --- Тип фігур --------------------------------------------------
        shape_title = QtWidgets.QLabel("Тип фігур")
        shape_title.setObjectName("SectionTitle")
        layout.addWidget(shape_title)

        self.combo_shape = QtWidgets.QComboBox()
        # Зберігаємо ShapeType-ключ у userData, тому виклик
        # currentData() повертає рядкову константу, а не локалізований
        # текст для UI.
        self.combo_shape.addItem(
            "Прямокутники (швидко, O(N))", ShapeType.RECTANGLES
        )
        self.combo_shape.addItem(
            "L-/U-форми (6–8 вершин)", ShapeType.L_U_SHAPES
        )
        self.combo_shape.addItem(
            "Складні ізотетичні (до 12 вершин)", ShapeType.COMPLEX
        )
        layout.addWidget(self.combo_shape)

        self.button_generate = QtWidgets.QPushButton("Згенерувати")
        layout.addWidget(self.button_generate)

        # --- Дії --------------------------------------------------------
        actions_title = QtWidgets.QLabel("Дії")
        actions_title.setObjectName("SectionTitle")
        layout.addWidget(actions_title)

        self.button_compute = QtWidgets.QPushButton("Обчислити перетин")
        self.button_clear = QtWidgets.QPushButton("Очистити")
        self.button_clear.setObjectName("ClearButton")
        self.button_benchmark = QtWidgets.QPushButton("Бенчмарк")
        self.button_benchmark.setObjectName("BenchmarkButton")
        layout.addWidget(self.button_compute)
        layout.addWidget(self.button_clear)
        layout.addWidget(self.button_benchmark)

        # --- Демонстраційні пресети -----------------------------------
        preset_title = QtWidgets.QLabel("Демонстрація")
        preset_title.setObjectName("SectionTitle")
        layout.addWidget(preset_title)

        self.combo_preset = QtWidgets.QComboBox()
        self.combo_preset.addItem("— Пресет для демонстрації —", None)
        self.combo_preset.addItem("Дві L-форми", "two_l")
        self.combo_preset.addItem("U + прямокутник", "u_rect")
        self.combo_preset.addItem("Три T з ядром", "three_t")
        self.combo_preset.addItem("Хрест + прямокутник", "cross_rect")
        layout.addWidget(self.combo_preset)

        # --- Статистика -------------------------------------------------
        stats_group = QtWidgets.QGroupBox("Статистика")
        stats_layout = QtWidgets.QGridLayout(stats_group)
        stats_layout.setColumnStretch(1, 1)

        self._lbl_count = QtWidgets.QLabel("0")
        self._lbl_count.setObjectName("StatValue")
        self._lbl_time = QtWidgets.QLabel("0.000 мс")
        self._lbl_time.setObjectName("StatValue")
        self._lbl_area = QtWidgets.QLabel("0.0")
        self._lbl_area.setObjectName("StatValue")
        self._lbl_perimeter = QtWidgets.QLabel("0.0")
        self._lbl_perimeter.setObjectName("StatValue")
        self._lbl_decomp = QtWidgets.QLabel("0")
        self._lbl_decomp.setObjectName("StatValue")

        header_count = QtWidgets.QLabel("Фігур на полотні")
        header_count.setObjectName("StatHeader")
        header_time = QtWidgets.QLabel("Час обчислення")
        header_time.setObjectName("StatHeader")
        header_area = QtWidgets.QLabel("Площа перетину (пкс²)")
        header_area.setObjectName("StatHeader")
        header_perim = QtWidgets.QLabel("Периметр перетину (пкс)")
        header_perim.setObjectName("StatHeader")
        header_decomp = QtWidgets.QLabel("Прямокутників у розкладі")
        header_decomp.setObjectName("StatHeader")

        right = QtCore.Qt.AlignmentFlag.AlignRight
        stats_layout.addWidget(header_count, 0, 0)
        stats_layout.addWidget(self._lbl_count, 0, 1, alignment=right)
        stats_layout.addWidget(header_time, 1, 0)
        stats_layout.addWidget(self._lbl_time, 1, 1, alignment=right)
        stats_layout.addWidget(header_area, 2, 0)
        stats_layout.addWidget(self._lbl_area, 2, 1, alignment=right)
        stats_layout.addWidget(header_perim, 3, 0)
        stats_layout.addWidget(self._lbl_perimeter, 3, 1, alignment=right)
        stats_layout.addWidget(header_decomp, 4, 0)
        stats_layout.addWidget(self._lbl_decomp, 4, 1, alignment=right)

        layout.addWidget(stats_group)
        layout.addStretch(1)

    # ------------------------------------------------------------------
    # Сигнали
    # ------------------------------------------------------------------

    def _wire_signals(self) -> None:
        self.radio_manual.toggled.connect(self._on_mode_changed)
        self.radio_random.toggled.connect(self._on_mode_changed)
        self.combo_shape.currentIndexChanged.connect(self._on_shape_changed)
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        self.button_generate.clicked.connect(
            lambda: self.generate_requested.emit(self.spin_count.value())
        )
        self.button_compute.clicked.connect(self.compute_requested.emit)
        self.button_clear.clicked.connect(self.clear_requested.emit)
        self.button_benchmark.clicked.connect(self.benchmark_requested.emit)

    def _on_preset_changed(self) -> None:
        key = self.combo_preset.currentData()
        if isinstance(key, str) and key:
            self.preset_requested.emit(key)
            # Повертаємо на «плейсхолдер», щоб повторний вибір
            # того самого пресета теж генерував сигнал.
            self.combo_preset.blockSignals(True)
            self.combo_preset.setCurrentIndex(0)
            self.combo_preset.blockSignals(False)

    def _on_mode_changed(self) -> None:
        mode = InputMode.MANUAL if self.radio_manual.isChecked() else InputMode.RANDOM
        is_random = mode == InputMode.RANDOM
        self.spin_count.setEnabled(is_random)
        self.button_generate.setEnabled(is_random)
        # Тип фігур активний в обох режимах: у ручному він керує
        # інструментом малювання (прямокутник чи клік-по-клік контур).
        self.combo_shape.setEnabled(True)
        self.mode_changed.emit(mode)

    def _on_shape_changed(self) -> None:
        self.shape_type_changed.emit(self.current_shape_type())

    # ------------------------------------------------------------------
    # Публічний API
    # ------------------------------------------------------------------

    def current_mode(self) -> str:
        return InputMode.MANUAL if self.radio_manual.isChecked() else InputMode.RANDOM

    def current_shape_type(self) -> str:
        data = self.combo_shape.currentData()
        if isinstance(data, str):
            return data
        return ShapeType.RECTANGLES

    def update_statistics(self, snapshot: StatisticsSnapshot) -> None:
        """Оновлює текстові поля статистики."""

        self._lbl_count.setText(f"{snapshot.rectangle_count}")
        self._lbl_time.setText(f"{snapshot.elapsed_ms:.3f} мс")
        self._lbl_area.setText(f"{snapshot.intersection_area:.1f}")
        self._lbl_perimeter.setText(f"{snapshot.intersection_perimeter:.1f}")
        self._lbl_decomp.setText(f"{snapshot.intersection_rect_count}")
