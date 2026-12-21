from __future__ import annotations
    
import numpy as np
from .config import MAX_DTW_DISTANCE
from .dataset import GestureDataset


def _resample(sequence: np.ndarray, length: int = 30) -> np.ndarray:
    """Нормализует длительность последовательности к фиксированному числу кадров."""
    if len(sequence) == length:
        return sequence
    old = np.linspace(0.0, 1.0, len(sequence))
    new = np.linspace(0.0, 1.0, length)
    return np.stack(
        [np.interp(new, old, sequence[:, col]) for col in range(sequence.shape[1])],
        axis=1
    ).astype(np.float32)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW с локальным евклидовым расстоянием и нормализацией по длине пути."""
    a = _resample(a)
    b = _resample(b)
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.mean(np.abs(a[i - 1] - b[j - 1])))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


class GestureRecognizer:
    def __init__(self, dataset: GestureDataset):
        self.dataset = dataset

    def recognize(self, sequence: np.ndarray):
        examples = self.dataset.load_all()
        if not examples:
            return None, None

        scores = []
        for name, template, _ in examples:
            distance = dtw_distance(sequence, template)
            scores.append((distance, name))

        scores.sort(key=lambda item: item[0])
        best_distance, best_name = scores[0]
        if best_distance > MAX_DTW_DISTANCE:
            return None, best_distance
        return best_name, best_distance
