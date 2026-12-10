import numpy as np
import pandas as pd


def test_stage_from_cumulative_probs_is_monotone():
    from ordinal import stage_from_cum_probs

    probs = np.array([[0.9, 0.95, 0.2, 0.1], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    assert stage_from_cum_probs(probs).tolist() == [3, 1, 5]


def test_ordinal_predicts_stages_1_to_5():
    from ordinal import OrdinalStageClassifier

    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(1, 6, n)
    X = pd.DataFrame({"x": y + rng.normal(0, 0.3, n), "noise": rng.normal(size=n)})
    groups = np.arange(n) // 6
    clf = OrdinalStageClassifier({"learning_rate": 0.1, "num_leaves": 7, "verbosity": -1, "random_state": 0})
    clf.fit(X, y, groups)
    pred = clf.predict(X)
    assert set(pred) <= {1, 2, 3, 4, 5}
    assert np.mean(pred == y) > 0.8
    assert not hasattr(clf, "predict_proba")
