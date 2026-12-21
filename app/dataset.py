from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np

from .config import DATASET_DIR


class GestureDataset:
    """Хранит один или несколько примеров каждого жеста в отдельных JSON-файлах."""

    def __init__(self, directory: Path = DATASET_DIR):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def slug(name: str) -> str:
        name = name.strip()
        name = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
        if not name:
            raise ValueError("Введите название жеста.")
        return name[:80]

    def save(self, name: str, sequence: np.ndarray):
        slug = self.slug(name)
        if sequence.ndim != 2 or sequence.shape[0] < 2:
            raise ValueError("Недостаточно кадров для сохранения жеста.")
        path = self.directory / f"{slug}.json"
        payload = {
            "name": name.strip(),
            "feature_version": 1,
            "frames": sequence.astype(float).tolist(),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def load_all(self):
        examples = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                seq = np.asarray(payload["frames"], dtype=np.float32)
                if seq.ndim == 2 and len(seq) >= 2:
                    examples.append((payload["name"], seq, path))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return examples

    def names(self):
        return sorted({name for name, _, _ in self.load_all()})
