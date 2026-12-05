import sys
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

from uavmot.detector import YoloDetector
from uavmot.tracker import AdaptiveTracker
from uavmot.video import process_video


class VideoWorker(QThread):
    progress_changed = Signal(float, str)
    completed = Signal(dict, str, str)
    failed = Signal(str)

    def __init__(self, video_path: str, weights: str, output_dir: str,
                 image_size: int, high_confidence: float, low_confidence: float,
                 max_lost: int, min_hits: int, device: str,
                 camera_motion_compensation: bool, tiled_inference: bool,
                 diagnostic_overlay: bool,
                 vehicle_only: bool):
        super().__init__()
        self.video_path = video_path
        self.weights = weights
        self.output_dir = output_dir
        self.image_size = image_size
        self.high_confidence = high_confidence
        self.low_confidence = low_confidence
        self.max_lost = max_lost
        self.min_hits = min_hits
        self.device = device
        self.camera_motion_compensation = camera_motion_compensation
        self.tiled_inference = tiled_inference
        self.diagnostic_overlay = diagnostic_overlay
        self.vehicle_only = vehicle_only

    def run(self):
        try:
            output_dir = Path(self.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(self.video_path).stem
            video_output = output_dir / f"{stem}_tracked.mp4"
            csv_output = output_dir / f"{stem}_tracks.csv"
            self.progress_changed.emit(0.0, "Завантаження моделі YOLO…")
            detector = YoloDetector(
                self.weights, image_size=self.image_size, device=self.device,
                tiled=self.tiled_inference,
                vehicle_only=self.vehicle_only,
            )
            tracker = AdaptiveTracker(
                max_lost=self.max_lost, min_hits=self.min_hits,
                high_confidence=self.high_confidence,
                low_confidence=self.low_confidence,
            )
            stats = process_video(
                self.video_path, str(video_output), str(csv_output), detector, tracker,
                confidence=self.low_confidence, image_size=self.image_size,
                diagnostic_overlay=self.diagnostic_overlay,
                camera_motion_compensation=self.camera_motion_compensation,
                progress_callback=lambda value: self.progress_changed.emit(
                    value, f"Оброблено кадрів: {value:.0%}"
                ),
            )
            self.completed.emit(stats, str(video_output), str(csv_output))
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UAV-MOT — детекція та трекінг відео")
        self.resize(960, 760)
        self.worker = None
        self.output_video = None
        self.output_csv = None
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        title = QLabel("Детекція та трекінг об’єктів у відео з БПЛА")
        title.setObjectName("title")
        subtitle = QLabel("Завантажте відео, задайте параметри та сформуйте траєкторії об’єктів.")
        subtitle.setObjectName("subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        files_box = QGroupBox("Вхідні дані")
        files_form = QFormLayout(files_box)
        self.video_edit = QLineEdit()
        self.video_edit.setReadOnly(True)
        video_row = QHBoxLayout()
        video_row.addWidget(self.video_edit, 1)
        video_button = QPushButton("Вибрати відео…")
        video_button.clicked.connect(self._choose_video)
        video_row.addWidget(video_button)
        files_form.addRow("Відеофайл", video_row)

        self.weights_edit = QLineEdit("visdrone-yolo26n")
        self.weights_edit.setToolTip("Спеціалізована модель VisDrone; ваги завантажуються автоматично під час першого запуску.")
        weights_row = QHBoxLayout()
        weights_row.addWidget(self.weights_edit, 1)
        weights_button = QPushButton("Вибрати ваги…")
        weights_button.clicked.connect(self._choose_weights)
        weights_row.addWidget(weights_button)
        files_form.addRow("Модель YOLO", weights_row)

        default_output = Path.home() / "Videos" / "UAV-MOT"
        self.output_edit = QLineEdit(str(default_output))
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit, 1)
        output_button = QPushButton("Папка…")
        output_button.clicked.connect(self._choose_output)
        output_row.addWidget(output_button)
        files_form.addRow("Папка результатів", output_row)
        layout.addWidget(files_box)

        settings_box = QGroupBox("Параметри обробки")
        settings_form = QFormLayout(settings_box)
        self.image_size = QSpinBox()
        self.image_size.setRange(320, 1920)
        self.image_size.setSingleStep(160)
        self.image_size.setValue(960)
        settings_form.addRow("Розмір кадру детектора", self.image_size)
        self.high_confidence = self._double_spin(0.10, 0.95, 0.55)
        settings_form.addRow("Поріг високої впевненості", self.high_confidence)
        self.low_confidence = self._double_spin(0.01, 0.50, 0.15)
        settings_form.addRow("Нижній поріг повторного зіставлення", self.low_confidence)
        self.max_lost = QSpinBox()
        self.max_lost.setRange(1, 300)
        self.max_lost.setValue(30)
        settings_form.addRow("Зберігати втрачений трек, кадрів", self.max_lost)
        self.min_hits = QSpinBox()
        self.min_hits.setRange(1, 10)
        self.min_hits.setValue(3)
        settings_form.addRow("Спостережень для підтвердження ID", self.min_hits)
        self.device_edit = QLineEdit()
        self.device_edit.setPlaceholderText("Порожньо — автоматично; приклади: cpu, 0")
        settings_form.addRow("Пристрій обчислення", self.device_edit)
        self.gmc_check = QCheckBox("Компенсувати рух камери під час зіставлення")
        self.gmc_check.setChecked(True)
        settings_form.addRow("Глобальний рух камери", self.gmc_check)
        self.tiled_check = QCheckBox("Обробляти кадр частинами 2×2 з перекриттям")
        self.tiled_check.setChecked(True)
        settings_form.addRow("Режим для дрібних об’єктів", self.tiled_check)
        self.diagnostic_check = QCheckBox("Показувати рамки сирих детекцій")
        self.diagnostic_check.setChecked(True)
        settings_form.addRow("Діагностичне відео", self.diagnostic_check)
        self.vehicle_check = QCheckBox("Залишати транспортні класи VisDrone та COCO")
        self.vehicle_check.setChecked(True)
        settings_form.addRow("Фільтр класів для цього відео", self.vehicle_check)
        layout.addWidget(settings_box)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Запустити обробку")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._start)
        controls.addWidget(self.start_button)
        self.open_video_button = QPushButton("Відкрити результат")
        self.open_video_button.setEnabled(False)
        self.open_video_button.clicked.connect(self._open_video)
        controls.addWidget(self.open_video_button)
        self.open_folder_button = QPushButton("Відкрити папку")
        self.open_folder_button.clicked.connect(self._open_folder)
        controls.addWidget(self.open_folder_button)
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status_label = QLabel("Очікується відеофайл.")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Тут з’явиться стан обробки та підсумок результатів.")
        self.log.setMaximumHeight(130)
        layout.addWidget(self.log)
        self.setCentralWidget(root)

    @staticmethod
    def _double_spin(minimum: float, maximum: float, value: float):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(0.01)
        spin.setDecimals(2)
        spin.setValue(value)
        return spin

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow { background: #f4f6f8; }
            QWidget { color: #202833; font-size: 10pt; }
            QLabel#title { font-size: 19pt; font-weight: 700; color: #14263d; }
            QLabel#subtitle { color: #5d6b7a; padding-bottom: 4px; }
            QGroupBox { background: white; border: 1px solid #dbe1e8; border-radius: 8px;
                        margin-top: 10px; padding: 16px 12px 12px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit { background: white;
                border: 1px solid #cbd4de; border-radius: 5px; padding: 7px; }
            QPushButton { background: white; border: 1px solid #cbd4de; border-radius: 6px;
                padding: 9px 14px; font-weight: 600; }
            QPushButton:hover { background: #edf2f7; }
            QPushButton#primary { background: #1f5fae; color: white; border: 0; }
            QPushButton#primary:hover { background: #194f92; }
            QPushButton:disabled { color: #8793a1; background: #e8edf2; }
            QProgressBar { background: white; border: 1px solid #cbd4de; border-radius: 5px;
                text-align: center; height: 20px; }
            QProgressBar::chunk { background: #2f80d0; border-radius: 4px; }
            QLabel#status { color: #4b5a6a; }
        """)

    def _choose_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Вибрати відео", "", "Відеофайли (*.mp4 *.avi *.mov *.mkv);;Усі файли (*.*)"
        )
        if path:
            self.video_edit.setText(path)
            self.status_label.setText("Відеофайл вибрано. Можна запускати обробку.")

    def _choose_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "Вибрати ваги YOLO", "", "Ваги моделі (*.pt)")
        if path:
            self.weights_edit.setText(path)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Вибрати папку результатів", self.output_edit.text())
        if path:
            self.output_edit.setText(path)

    def _start(self):
        video = self.video_edit.text().strip()
        weights = self.weights_edit.text().strip()
        output = self.output_edit.text().strip()
        if not video or not Path(video).is_file():
            QMessageBox.warning(self, "Немає відео", "Виберіть наявний відеофайл.")
            return
        if not weights:
            QMessageBox.warning(self, "Не вказано модель", "Введіть назву моделі або виберіть файл ваг YOLO.")
            return
        if self.low_confidence.value() > self.high_confidence.value():
            QMessageBox.warning(self, "Перевірте пороги", "Нижній поріг має бути не більшим за високий.")
            return
        self.start_button.setEnabled(False)
        self.open_video_button.setEnabled(False)
        self.progress.setValue(0)
        self.log.clear()
        self.status_label.setText("Підготовка обробки…")
        self.worker = VideoWorker(
            video, weights, output, self.image_size.value(),
            self.high_confidence.value(), self.low_confidence.value(),
            self.max_lost.value(), self.min_hits.value(), self.device_edit.text().strip(),
            self.gmc_check.isChecked(), self.tiled_check.isChecked(), self.diagnostic_check.isChecked(),
            self.vehicle_check.isChecked(),
        )
        self.worker.progress_changed.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_progress(self, value: float, message: str):
        self.progress.setValue(int(value * 100))
        self.status_label.setText(message)

    def _on_completed(self, stats: dict, video_path: str, csv_path: str):
        self.output_video, self.output_csv = video_path, csv_path
        self.start_button.setEnabled(True)
        self.open_video_button.setEnabled(True)
        self.status_label.setText("Обробку завершено.")
        summary = (
            f"Кадрів: {stats['frames']} | Детекцій: {stats['detections']} "
            f"у {stats['frames_with_detections']} кадрах | Треків: {stats['tracks']} | "
            f"Записів у CSV: {stats['rows']} | Розмір: {stats['width']}×{stats['height']}"
        )
        self.log.setPlainText(f"{summary}\nВідео: {video_path}\nCSV: {csv_path}")
        QMessageBox.information(self, "Готово", f"Обробку завершено.\n\n{summary}")

    def _on_failed(self, message: str):
        self.start_button.setEnabled(True)
        self.status_label.setText("Не вдалося завершити обробку.")
        self.log.setPlainText(message)
        QMessageBox.critical(self, "Помилка обробки", message)

    def _open_video(self):
        if self.output_video and Path(self.output_video).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.output_video))

    def _open_folder(self):
        folder = Path(self.output_edit.text().strip())
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("UAV-MOT")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

