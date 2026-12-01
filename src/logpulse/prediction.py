"""Extension point for a future *supervised* failure-prediction model. Interface only.

LogPulse today flags unusual windows (unsupervised) and scores risk with transparent rules; it
does not predict failures. Given labelled incident history ("a failure happened at T"), a
supervised model could estimate P(failure within a horizon | recent windows) from the same
feature matrices. This protocol is where such a model would plug in. Nothing implements it
and nothing calls it yet, on purpose: building it needs incident labels this project lacks.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from logpulse.features import Matrix


class FailurePredictor(Protocol):
    horizon: timedelta  # how far ahead a prediction looks

    def fit(self, features: Matrix, failed_within_horizon: NDArray[np.bool_]) -> None:
        """Learn from windows labelled with whether a failure followed within ``horizon``."""
        ...

    def predict_proba(self, features: Matrix) -> NDArray[np.float64]:
        """Probability, per window, that a failure follows within ``horizon``."""
        ...
