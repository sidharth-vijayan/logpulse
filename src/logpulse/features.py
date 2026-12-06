"""Window -> feature vector.

Columns: one count per template seen in training, then per-window statistics. Templates the
training data never produced get no column of their own; they show up in
``unseen_templates`` instead.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.typing import NDArray

from logpulse.windows import Window

Matrix = NDArray[np.float64]

STAT_COLUMNS = (
    "total",
    "errors",
    "warnings",
    "error_ratio",
    "warning_ratio",
    "unique_templates",
    "unseen_templates",
    # window volume / median volume of the previous BURST_LOOKBACK windows (median, so one
    # incident doesn't make the next ten normal windows look like a traffic drop); always 1 for
    # sessions, whose predecessors are unrelated sessions (docs/detector-study.md)
    "burst",
)
BURST_LOOKBACK = 10


@dataclass(frozen=True)
class FeatureSpace:
    """The column layout learned from training windows."""

    template_ids: tuple[int, ...]
    sessions: bool = False  # windows are sessions: no burst

    @classmethod
    def fit(cls, windows: Iterable[Window], *, sessions: bool = False) -> FeatureSpace:
        seen: set[int] = set()
        for window in windows:
            seen.update(window.counts)
        return cls(tuple(sorted(seen)), sessions)

    @property
    def columns(self) -> list[str]:
        return [f"template_{t}" for t in self.template_ids] + list(STAT_COLUMNS)

    def transform(self, windows: Sequence[Window]) -> Matrix:
        """One row per window. Pass windows in time order: ``burst`` looks back along them."""
        column = {template_id: i for i, template_id in enumerate(self.template_ids)}
        n_templates = len(self.template_ids)
        matrix = np.zeros((len(windows), n_templates + len(STAT_COLUMNS)))
        recent: deque[int] = deque(maxlen=BURST_LOOKBACK)
        for row, window in enumerate(windows):
            unseen = 0
            for template_id, count in window.counts.items():
                col = column.get(template_id)
                if col is None:
                    unseen += 1
                else:
                    matrix[row, col] = count
            total = max(window.total, 1)
            baseline = max(median(recent), 1) if recent else total
            matrix[row, n_templates:] = (
                window.total,
                window.errors,
                window.warnings,
                window.errors / total,
                window.warnings / total,
                len(window.counts),
                unseen,
                1.0 if self.sessions else window.total / baseline,
            )
            recent.append(window.total)
        return matrix
