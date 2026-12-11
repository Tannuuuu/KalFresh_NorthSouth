import pytest


def _all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _all_keys(v)


@pytest.fixture(scope="module")
def result(heldout_image_path):
    from predict import predict

    return predict(heldout_image_path)


@pytest.mark.dataset
@pytest.mark.bundle
def test_no_confidence_keys(result):
    assert not [k for k in _all_keys(result) if "conf" in k.lower()]


@pytest.mark.dataset
@pytest.mark.bundle
def test_predict_has_no_humidity_param(result):
    import inspect

    from predict import predict

    assert "humidity_pct" not in inspect.signature(predict).parameters
    assert not [k for k in _all_keys(result) if "humid" in k.lower()]


@pytest.mark.dataset
@pytest.mark.bundle
def test_early_warning_rule(result):
    from config import EARLY_WARNING_DAYS

    expected = result["ripening_stage"] <= 2 and result["days_left"] <= EARLY_WARNING_DAYS
    assert result["early_warning"] is expected
    assert result["early_warning_text"] == (
        f"Looks unripe, but forecast to reach end of shelf life within {result['days_left']:.1f} days."
    )


def test_early_warning_helper():
    from predict import early_warning

    assert early_warning(2, 3.0)[0] is True
    assert early_warning(1, 0.5)[0] is True
    assert early_warning(3, 1.0)[0] is False
    assert early_warning(2, 3.1)[0] is False
    assert early_warning(2, 2.04)[1] == "Looks unripe, but forecast to reach end of shelf life within 2.0 days."


def test_sell_window_per_stage():
    from predict import get_fefo_action, sell_window

    cases = {1: "Firm", 2: "Softening", 3: "Ripe", 4: "Fully Ripe", 5: "Overripe"}
    for stage, window in cases.items():
        assert sell_window(stage)["window"] == window, stage
    assert sell_window(4)["action"] == "Sell today or use in prepared food"
    assert sell_window(5)["action"] == "Remove from sale"
    for bad in (0, 6):
        with pytest.raises(ValueError):
            sell_window(bad)
    assert get_fefo_action(3) == sell_window(3)


@pytest.mark.dataset
@pytest.mark.bundle
def test_output_has_stage_and_window(result):
    from config import STAGE_NAMES

    assert result["ripening_stage_name"] == STAGE_NAMES[result["ripening_stage"]]
    assert result["sell_window"] in {"Firm", "Softening", "Ripe", "Fully Ripe", "Overripe"}
    assert isinstance(result["action"], str)
    for gone in ("quality_grade", "quality_tier_code", "quality_summary", "market_value_tier"):
        assert gone not in result
