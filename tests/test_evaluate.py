import pytest


@pytest.mark.dataset
@pytest.mark.bundle
def test_evaluate_pipeline_reports_metrics(heldout_df):
    from evaluate import evaluate_pipeline

    rows = heldout_df.head(4)
    out = evaluate_pipeline(rows)
    assert out["n_images"] == 4
    assert 0.0 <= out["stage_accuracy"] <= 1.0
    assert out["stage_mae"] >= 0.0
    assert out["days_left_mae"] >= 0.0
    assert len(out["per_image"]) == 4


@pytest.mark.dataset
@pytest.mark.bundle
def test_evaluate_raw_reports_accuracy():
    from evaluate import evaluate_raw

    out = evaluate_raw()
    assert 0.0 <= out["stage_accuracy"] <= 1.0


@pytest.mark.dataset
@pytest.mark.bundle
def test_evaluate_pipeline_counts_rejected_images(heldout_df):
    import copy

    from evaluate import evaluate_pipeline
    from predict import load_bundle

    b = copy.copy(load_bundle())
    b["feature_ranges"] = {k: (1e9, 2e9) for k in b["feature_ranges"]}
    out = evaluate_pipeline(heldout_df.head(3), bundle=b)
    assert out["n_rejected"] == 3
    assert out["n_answered"] == 0


def _toy_pool():
    import pandas as pd

    fruit = pd.DataFrame({"Sample": [1], "End_Of_Life_Day": [1]})
    preds = pd.DataFrame({"Sample": [1, 1], "age": [0, 1], "pred_days": [1.0, 0.0]})
    return fruit, preds


def test_simulate_single_fruit_type_exact():
    from evaluate import simulate_policy

    fruit, preds = _toy_pool()
    out = simulate_policy(fruit, preds, policy="FIFO", seed=0, n_days=3, arrivals=2, demand=1)
    # day0: +2, sell 1 | day1: 1 expires, +2, sell 1 | day2: 1 expires, +2, sell 1
    assert (out["arrived"], out["wasted"], out["sold"]) == (6, 2, 3)
    assert out["waste_pct"] == pytest.approx(100 * 2 / 6)


def test_fefo_with_perfect_forecast_not_worse_than_fifo():
    import numpy as np
    import pandas as pd

    from evaluate import simulate_policy

    fruit = pd.DataFrame({"Sample": [1, 2], "End_Of_Life_Day": [2, 8]})
    preds = pd.DataFrame([{"Sample": s, "age": a, "pred_days": float(max(0, e - a))}
                          for s, e in [(1, 2), (2, 8)] for a in range(10)])
    fifo = [simulate_policy(fruit, preds, "FIFO", seed, 30, 3, 2)["waste_pct"] for seed in range(10)]
    fefo = [simulate_policy(fruit, preds, "FEFO", seed, 30, 3, 2)["waste_pct"] for seed in range(10)]
    assert np.mean(fefo) < np.mean(fifo)


def test_perceptibility_delta_e():
    import pandas as pd

    from evaluate import perceptibility

    df = pd.DataFrame({
        "Sample": [1, 1, 1, 2, 2],
        "Day of Experiment": [0, 1, 2, 0, 1],
        "Ripening Index Classification": [1, 1, 2, 1, 2],
        "l_mean": [50.0, 50.0, 53.0, 40.0, 40.0],
        "a_mean": [0.0, 0.0, 4.0, 0.0, 1.0],
        "b_mean": [0.0, 0.0, 0.0, 0.0, 0.0],
    })
    out = perceptibility(df)
    assert out["n_fruit"] == 2
    assert out["median"] == pytest.approx(3.0)
    assert out["share_below_jnd"] == pytest.approx(0.5)


def test_reports_utf8(tmp_path):
    from evaluate import write_reports

    write_reports({"note": "10 °C"}, "# Metrics\nTested at 10 °C – 23 °C\n", str(tmp_path))
    text = (tmp_path / "metrics.md").read_text(encoding="utf-8")
    assert "°C" in text and "–" in text
    assert "°C" in (tmp_path / "metrics.json").read_text(encoding="utf-8")


def test_summarise_reports_group_accuracy():
    import numpy as np
    import pandas as pd

    from evaluate import summarise

    per = pd.DataFrame({
        "true_stage": [1, 2, 3, 4, 5, 2],
        "pred_stage": [1, 3, 2, 5, 4, 1],
        "true_days": [6.0, 4.0, 2.0, 0.0, 0.0, 4.0],
        "pred_days": [6.0, 4.0, 2.0, 0.0, 0.0, 4.0],
        "error": [None] * 6,
    })
    s = summarise(per)
    # groups: 1 | 2-3 | 4-5 -> only the last row (2 predicted as 1) is in the wrong group
    assert s["group_accuracy"] == 5 / 6
    assert s["stage_accuracy"] == 1 / 6
    assert np.isclose(s["within_one_stage"], 1.0)  # every row is at most one stage off
