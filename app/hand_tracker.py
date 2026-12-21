from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """Получает 21 landmark для каждой найденной руки и рисует скелет."""

    def __init__(self, max_hands: int = 2):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        annotated = frame.copy()
        hand_vectors = []

        if result.multi_hand_landmarks:
            handedness = result.multi_handedness or []
            for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
                self.mp_draw.draw_landmarks(
                    annotated, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                # Нормализованные координаты x/y/z всех 21 точек.
                points = np.array(
                    [[p.x, p.y, p.z] for p in hand_landmarks.landmark],
                    dtype=np.float32,
                )
                label = "Unknown"
                if idx < len(handedness):
                    label = handedness[idx].classification[0].label

                # Приводим каждую руку к фиксированному слоту: Left / Right.
                hand_vectors.append((label, points))

        # Порядок слотов постоянен: левая, затем правая. Отсутствующая рука — нули.
        slots = {"Left": np.zeros((21, 3), np.float32),
                 "Right": np.zeros((21, 3), np.float32)}
        visible = {"Left": False, "Right": False}
        for label, points in hand_vectors:
            if label in slots:
                slots[label] = points
                visible[label] = True

        # Маски видимости важны: нулевые координаты не должны выглядеть как рука.
        vector = np.concatenate([
            slots["Left"].flatten(),
            slots["Right"].flatten(),
            np.array([float(visible["Left"]), float(visible["Right"])], np.float32)
        ])
        return annotated, vector, sum(visible.values())

    def close(self):
        self.hands.close()
