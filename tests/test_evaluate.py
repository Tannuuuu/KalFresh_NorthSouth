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
