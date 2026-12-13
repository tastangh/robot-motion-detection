"""Ground-truth reference parser and binary motion accuracy/F1 evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotionEvaluation:
    correct: int
    total: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float


class MotionEvaluator:
    """Loads reference robot-motion matrices and computes binary classification metrics."""

    @staticmethod
    def load_matrix(path: Path) -> np.ndarray:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 10:
                rows.append([int(x) for x in parts[1:10]])
        return np.asarray(rows, dtype=np.int64)

    @staticmethod
    def compare(reference: np.ndarray, prediction: np.ndarray) -> MotionEvaluation:
        n = min(len(reference), len(prediction))
        ref = reference[:n].ravel()
        pred = prediction[:n].ravel()
        tp = int(np.sum((ref == 1) & (pred == 1)))
        tn = int(np.sum((ref == 0) & (pred == 0)))
        fp = int(np.sum((ref == 0) & (pred == 1)))
        fn = int(np.sum((ref == 1) & (pred == 0)))
        total = len(ref)
        correct = tp + tn
        acc = correct / total if total else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return MotionEvaluation(correct, total, acc, prec, rec, f1)
