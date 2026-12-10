"""
ordinal.py - Ordinal ripening-stage model and grouped early stopping.

OrdinalStageClassifier fits K-1 = 4 binary LightGBM classifiers for "stage > k"
(k = 1..4). Predicted stage = 1 + sum_k P(stage > k), after forcing the cumulative
probabilities to be non-increasing in k (running minimum), rounded and clipped to 1-5.
Probabilities are used only inside this class and are never returned.
"""

import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from sklearn.model_selection import GroupKFold

from config import EARLY_STOPPING_ROUNDS, LGBM_MAX_ESTIMATORS, N_FOLDS

N_STAGES = 5


def fit_grouped_early_stopping(model_cls, params: dict, X, y, groups, n_folds: int = N_FOLDS):
    """
    Choose n_estimators by early stopping on GroupKFold folds (groups = fruit), then refit
    on all rows with the mean best iteration. Returns the fitted model.
    """
    y = np.asarray(y)
    n_splits = min(n_folds, len(np.unique(groups)))
    best = []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = model_cls(n_estimators=LGBM_MAX_ESTIMATORS, **params)
        m.fit(X.iloc[tr], y[tr], eval_X=X.iloc[va], eval_y=y[va],
              callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        best.append(m.best_iteration_ or LGBM_MAX_ESTIMATORS)
    final = model_cls(n_estimators=max(1, int(round(np.mean(best)))), **params)
    final.fit(X, y)
    return final


def stage_from_cum_probs(cum: np.ndarray) -> np.ndarray:
    """cum[:, k-1] = P(stage > k). Returns integer stages 1-5."""
    mono = np.minimum.accumulate(np.asarray(cum, np.float64), axis=1)
    return np.clip(np.round(1.0 + mono.sum(axis=1)), 1, N_STAGES).astype(int)


class OrdinalStageClassifier:
    def __init__(self, params: dict):
        self.params = params
        self.models_ = []

    def fit(self, X, y, groups):
        y = np.asarray(y)
        self.models_ = [
            fit_grouped_early_stopping(LGBMClassifier, self.params, X, (y > k).astype(int), groups)
            for k in range(1, N_STAGES)
        ]
        return self

    def predict(self, X) -> np.ndarray:
        cum = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        return stage_from_cum_probs(cum)
