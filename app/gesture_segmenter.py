from __future__ import annotations

import time
import numpy as np

from .config import (
    STABLE_SECONDS, MIN_GESTURE_SECONDS, MAX_GESTURE_SECONDS, MOTION_THRESHOLD
)


class GestureSegmenter:
    """
    Буферизует кадры и выдаёт последовательность только после завершения движения.
    Использует скорость изменения landmark-координат, а не отдельный кадр.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = []
        self.started_at = None
        self.last_motion_at = None
        self.previous = None

    def update(self, vector: np.ndarray, hands_count: int):
        now = time.monotonic()

        # Не начинаем сегмент без хотя бы одной видимой руки.
        if hands_count == 0:
            if self.frames and self.started_at is not None:
                return self._finish_if_expired(now)
            self.reset()
            return None

        if self.previous is None:
            self.previous = vector.copy()
            self.started_at = now
            self.last_motion_at = now
            self.frames.append(vector.copy())
            return None

        # Учитываем только координаты landmarks; последние 2 значения — маски рук.
        current_xyz = vector[:-2]
        previous_xyz = self.previous[:-2]
        # Для отсутствующей руки координаты нулевые; маски учитываются отдельно.
        motion = float(np.mean(np.abs(current_xyz - previous_xyz)))
        visibility_changed = not np.array_equal(vector[-2:], self.previous[-2:])

        if motion > MOTION_THRESHOLD or visibility_changed:
            self.last_motion_at = now

        self.frames.append(vector.copy())
        self.previous = vector.copy()

        duration = now - self.started_at
        still_for = now - self.last_motion_at

        if duration >= MAX_GESTURE_SECONDS:
            return self._emit()

        if duration >= MIN_GESTURE_SECONDS and still_for >= STABLE_SECONDS:
            return self._emit()

        return None

    def _finish_if_expired(self, now):
        if self.started_at is None:
            return None
        if now - self.started_at >= MAX_GESTURE_SECONDS:
            return self._emit()
        return None

    def _emit(self):
        sequence = np.asarray(self.frames, dtype=np.float32)
        self.reset()
        return sequence
