"""Metric utilities for training.

``ContinuousAUC`` is a small streaming helper that accumulates predicted
scores and binary labels across mini-batches and computes the ROC-AUC over
everything seen since the last :meth:`reset`. It mirrors the interface expected
by the training loops (``update`` / ``compute`` / ``reset``).
"""

import numpy as np

__all__ = ["ContinuousAUC"]


def _to_numpy(x):
    """Best-effort conversion of a tensor/array-like to a flat numpy array."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x).reshape(-1)


class ContinuousAUC:
    """Accumulate (score, label) pairs and compute a running ROC-AUC."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._scores = []
        self._labels = []

    def update(self, scores, labels):
        self._scores.append(_to_numpy(scores))
        self._labels.append(_to_numpy(labels))

    def compute(self):
        if not self._scores:
            return 0.0
        y_score = np.concatenate(self._scores)
        y_true = np.concatenate(self._labels)
        # ROC-AUC is undefined until both classes are present.
        if len(np.unique(y_true)) < 2:
            return 0.0
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
