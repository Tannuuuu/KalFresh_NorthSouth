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
