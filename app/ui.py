from __future__ import annotations

import sys
import time
import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QLineEdit,
    QVBoxLayout, QHBoxLayout, QMessageBox, QListWidget, QGroupBox
)

from .config import CAMERA_INDEX
from .dataset import GestureDataset
from .gesture_segmenter import GestureSegmenter
from .hand_tracker import HandTracker
from .recognizer import GestureRecognizer


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Распознавание жестов РЖЯ")
        self.resize(1100, 760)

        self.dataset = GestureDataset()
        self.recognizer = GestureRecognizer(self.dataset)
        self.segmenter = GestureSegmenter()
        self.tracker = HandTracker(max_hands=2)
        self.capture = cv2.VideoCapture(CAMERA_INDEX)

        self.mode = "recognize"
        self.last_result = "Ожидание жеста…"
        self.last_distance = None
        self.last_sequence = None
        self.camera_ok = self.capture.isOpened()

        self.video = QLabel("Камера не найдена")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(720, 500)
        self.video.setStyleSheet("background:#171717;color:white;border-radius:8px")

        self.status = QLabel("Режим распознавания. Покажите жест перед камерой.")
        self.status.setWordWrap(True)
        self.result = QLabel("Результат: —")
        self.result.setStyleSheet("font-size:22px;font-weight:600")

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Название жеста, например: Привет")
        self.record_button = QPushButton("Записать пример жеста")
        self.record_button.clicked.connect(self.start_recording)
        self.recognize_button = QPushButton("Режим распознавания")
        self.recognize_button.clicked.connect(self.set_recognition_mode)
        self.refresh_button = QPushButton("Обновить библиотеку")
        self.refresh_button.clicked.connect(self.refresh_names)
        self.names = QListWidget()

        right = QVBoxLayout()
        mode_box = QGroupBox("Управление")
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.addWidget(self.recognize_button)
        mode_layout.addWidget(self.name_input)
        mode_layout.addWidget(self.record_button)
        mode_layout.addWidget(self.refresh_button)
        mode_layout.addWidget(self.names)
        mode_layout.addWidget(self.status)
        mode_layout.addWidget(self.result)
        right.addWidget(mode_box)
        right.addStretch()

        layout = QHBoxLayout()
        layout.addWidget(self.video, 3)
        layout.addLayout(right, 2)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        self.refresh_names()

        if not self.camera_ok:
            self.status.setText(
                "Не удалось открыть веб-камеру. Проверьте подключение или измените CAMERA_INDEX в app/config.py."
            )

    def start_recording(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Название жеста", "Сначала введите название жеста.")
            return
        self.mode = "record"
        self.record_name = name
        self.segmenter.reset()
        self.status.setText(
            f"Запись примера «{name}». Выполните жест и остановите руки. "
            "Сохранение произойдёт после паузы."
        )
        self.result.setText("Результат: идёт запись примера…")

    def set_recognition_mode(self):
        self.mode = "recognize"
        self.segmenter.reset()
        self.status.setText("Режим распознавания. Выполните жест и дождитесь окончания.")
        self.result.setText("Результат: —")

    def refresh_names(self):
        self.names.clear()
        self.names.addItems(self.dataset.names())

    def update_frame(self):
        if not self.camera_ok:
            return
        ok, frame = self.capture.read()
        if not ok:
            return

        frame = cv2.flip(frame, 1)
        annotated, vector, hands_count = self.tracker.process(frame)
        sequence = self.segmenter.update(vector, hands_count)

        if sequence is not None:
            self.last_sequence = sequence
            if self.mode == "record":
                try:
                    path = self.dataset.save(self.record_name, sequence)
                    self.status.setText(f"Пример сохранён: {path.name}")
                    self.result.setText(f"Добавлен жест: {self.record_name}")
                    self.refresh_names()
                except Exception as exc:
                    self.status.setText(f"Ошибка сохранения: {exc}")
                self.mode = "recognize"
            else:
                name, distance = self.recognizer.recognize(sequence)
                if name is None:
                    self.result.setText("Результат: жест не распознан")
                    self.status.setText(
                        "Совпадение не найдено или уверенность недостаточна. "
                        "Попробуйте повторить жест либо добавьте пример в библиотеку."
                    )
                else:
                    self.result.setText(f"Результат: {name}")
                    self.status.setText(f"Жест распознан. Расстояние DTW: {distance:.3f}")

        cv2.putText(
            annotated,
            f"Hands: {hands_count} | Mode: {self.mode}",
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video.setPixmap(pixmap)

    def closeEvent(self, event):
        self.timer.stop()
        if self.capture:
            self.capture.release()
        self.tracker.close()
        event.accept()


def run_app():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
