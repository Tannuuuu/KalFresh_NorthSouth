import os

import pandas as pd
import pytest

import config


@pytest.mark.dataset
def test_mask_fraction_within_limits_for_99pct():
    from dataset import CACHE_DIR

    fr = pd.read_csv(os.path.join(CACHE_DIR, "mask_fractions.csv"))["mask_fraction"]
    inside = fr.between(config.MASK_MIN_FRAC, config.MASK_MAX_FRAC)
    assert inside.mean() >= 0.99


@pytest.mark.dataset
def test_chroma_differs_stage1_vs_stage5():
    from dataset import build_or_load_dataset, get_train_test_split

    train, _ = get_train_test_split(build_or_load_dataset())
    by_stage = train.groupby("Ripening Index Classification")["chroma"].mean()
    assert abs(by_stage[1] - by_stage[5]) > 5.0


def test_split_uses_all_fruit_and_is_order_independent():
    from dataset import get_train_test_split

    df = pd.DataFrame({"Sample": list(range(1, 101)) * 2})
    _, test_a = get_train_test_split(df)
    _, test_b = get_train_test_split(df.sample(frac=1.0, random_state=1))
    assert set(test_a["Sample"]) == set(test_b["Sample"])
    assert test_a["Sample"].nunique() == 20


def test_histogram_percentile():
    import numpy as np

    from dataset import HIST_EDGES, histogram_percentile

    values = np.linspace(0, 10, 10001)
    hist = np.histogram(values, bins=HIST_EDGES)[0]
    assert histogram_percentile(hist, 99.0) == pytest.approx(9.9, abs=0.11)
