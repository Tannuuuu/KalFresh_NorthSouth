import numpy as np
import pandas as pd
import pytest


def _meta():
    return pd.DataFrame({
        "Sample": [1, 1, 1, 1, 2, 2, 3, 3],
        "Storage Group": ["T10"] * 4 + ["T10", "T10", "T20", "T20"],
        "Day of Experiment": [0, 2, 6, 8, 0, 4, 0, 3],
        "Ripening Index Classification": [1, 2, 4, 5, 1, 3, 2, 4],
    })


def test_rsl_counts_days_to_first_stage4():
    from dataset import add_targets

    df = add_targets(_meta())
    fruit1 = df[df["Sample"] == 1]
    assert fruit1["End_Of_Life_Day"].unique().tolist() == [6]
    assert fruit1["RSL"].tolist() == [6, 4, 0, 0]
    assert fruit1["storage_temp"].unique().tolist() == [10.0]


def test_censored_fruit_have_no_target_and_are_counted():
    from dataset import add_targets, censored_counts, labelled

    df = add_targets(_meta())
    assert df[df["Sample"] == 2]["RSL"].isna().all()
    assert censored_counts(df) == {"T10": 1, "T20": 0, "Tam": 0}
    assert 2 not in set(labelled(df)["Sample"])


def test_no_duplicate_targets():
    from dataset import add_targets

    cols = set(add_targets(_meta()).columns)
    assert not cols & {"Degradation_Index", "Quality_Score", "Onset_Day_5"}


def test_fit_q10():
    from train import fit_q10

    fruit = pd.DataFrame({"Storage Group": ["T10", "T10", "T20", "T20"], "End_Of_Life_Day": [18, 22, 9, 11]})
    assert fit_q10(fruit, {"T10": 10.0, "T20": 20.0}) == pytest.approx(2.0, abs=1e-9)


def test_rsl_at_reference_temperature():
    from train import rsl_at_reference

    assert rsl_at_reference(np.array([5.0]), np.array([10.0]), q10=2.0)[0] == pytest.approx(2.5)
    assert rsl_at_reference(np.array([5.0]), np.array([20.0]), q10=2.0)[0] == pytest.approx(5.0)


def test_train_bundle_contents():
    from config import T_REF_C
    from features import FEATURE_NAMES
    from train import train_bundle

    rng = np.random.default_rng(0)
    n = 300
    stage = rng.integers(1, 6, n)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    df["l_mean"] += stage
    df["Ripening Index Classification"] = stage
    df["RSL"] = (5 - stage).clip(0) * 2.0
    df["storage_temp"] = 20.0
    df["Sample"] = np.arange(n) // 3
    refs = {"ref_lab": [50, -10, 20], "bg_ref_bgr": [200, 200, 200], "delta_e_p99": 40}
    b = train_bundle(df, refs, q10=2.0)
    assert set(b) == {"stage_model", "rsl_ref_reg", "feature_names", "feature_refs", "q10", "t_ref_c",
                      "feature_ranges", "versions", "trained_at", "git_commit",
                      "colour_stage_model", "colour_rsl_ref_reg", "colour_feature_names"}
    from config import COLOUR_FEATURES
    assert b["colour_feature_names"] == list(COLOUR_FEATURES)
    assert b["t_ref_c"] == T_REF_C and b["q10"] == 2.0
    lo, hi = b["feature_ranges"]["l_mean"]
    assert lo < hi
