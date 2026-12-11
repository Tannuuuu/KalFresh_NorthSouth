import copy
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

import config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_KEYS = {
    "image_path", "ripening_stage", "ripening_stage_name", "ripeness_group", "ripeness_group_name", "days_left", "temperature_c",
    "sell_window", "action", "early_warning", "early_warning_text", "recommended_storage_c",
    "days_at_recommended", "days_gained", "recommendation_text", "warnings", "features", "colour_only",
}
FEATURE_KEYS = {"lightness_L", "red_green_a", "colour_distance_deltaE", "excess_green_index",
                "excess_red_index", "dark_skin_pct", "texture_energy", "fine_texture_laplacian"}


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)


@pytest.fixture(scope="module")
def bundle():
    from predict import load_bundle

    return load_bundle()


def test_sweep_monotone_smooth(bundle):
    from predict import shelf_life_at_temp

    days = [shelf_life_at_temp(10.0, t, bundle["q10"]) for t in range(0, 51)]
    for a, b in zip(days, days[1:]):
        assert b <= a
        assert (a - b) / a <= 0.15


@pytest.mark.dataset
def test_final_schema(heldout_image_path, bundle):
    from predict import predict

    res = predict(heldout_image_path, temperature_c=20.0, bundle=bundle)
    assert set(res) == FINAL_KEYS
    assert set(res["features"]) == FEATURE_KEYS
    assert res["warnings"] == []


@pytest.mark.dataset
def test_warnings_hot_cold(heldout_image_path, bundle):
    from predict import predict

    assert predict(heldout_image_path, temperature_c=45.0, bundle=bundle)["warnings"] == [config.WARN_HEAT]
    assert predict(heldout_image_path, temperature_c=9.0, bundle=bundle)["warnings"] == [config.WARN_CHILL]
    for t in (10.0, 5.0 + 5.0, 23.0, 30.0, 40.0):
        assert predict(heldout_image_path, temperature_c=t, bundle=bundle)["warnings"] == [], t


def test_warning_texts_verbatim():
    assert config.WARN_HEAT == "Above 40 °C: risk of heat damage. Move to cool storage."
    assert config.WARN_CHILL == "Below 10 °C: risk of chilling injury."
    assert not hasattr(config, "WARN_EXTRAPOLATED")


@pytest.mark.dataset
@pytest.mark.parametrize("temp", [60.0, -1.0])
def test_temperature_out_of_range_is_error(heldout_image_path, bundle, temp):
    from predict import predict

    assert predict(heldout_image_path, temperature_c=temp, bundle=bundle) == {
        "error": "Temperature must be between 0 and 50 °C."}


@pytest.mark.dataset
def test_no_banned_keys(heldout_image_path, bundle):
    from predict import predict

    res = predict(heldout_image_path, bundle=bundle)
    banned = ("confidence", "humidity", "grade", "market", "quality", "degradation", "internal")
    assert not [k for k in _keys(res) if any(b in k.lower() for b in banned)]


def test_blank_white_not_found(bundle):
    from predict import predict

    assert predict(np.full((300, 300, 3), 255, np.uint8), bundle=bundle) == {"error": "Fruit not found in image"}


def test_feature_name_mismatch_raises(bundle):
    from predict import check_bundle

    broken = dict(bundle, feature_names=bundle["feature_names"][:-1])
    with pytest.raises(ValueError, match="feature"):
        check_bundle(broken)


@pytest.mark.dataset
def test_at_or_below_10c_no_gain(heldout_image_path, bundle):
    from predict import predict

    res = predict(heldout_image_path, temperature_c=10.0, bundle=bundle)
    assert res["days_gained"] == 0
    assert res["recommendation_text"] == "Already at or below the recommended 10 °C."


@pytest.mark.dataset
@pytest.mark.parametrize("temp", [0.0, 5.0, 9.0, 10.0])
def test_cold_storage_never_shows_less_life(heldout_image_path, bundle, temp):
    """At or below 10 °C the fruit is already cold-stored: the target is the current temperature."""
    from predict import predict

    res = predict(heldout_image_path, temperature_c=temp, bundle=bundle)
    assert res["recommended_storage_c"] == temp
    assert res["days_at_recommended"] == res["days_left"]
    assert res["days_gained"] == 0


@pytest.mark.dataset
@pytest.mark.parametrize("temp", [10.5, 15.0, 23.0, 40.0])
def test_recommended_life_at_least_current(heldout_image_path, bundle, temp):
    from predict import predict

    res = predict(heldout_image_path, temperature_c=temp, bundle=bundle)
    assert res["days_at_recommended"] >= res["days_left"]
    assert res["days_gained"] >= 0


@pytest.mark.dataset
def test_gain_above_10c(heldout_image_path, bundle):
    from predict import predict

    res = predict(heldout_image_path, temperature_c=20.0, bundle=bundle)
    assert res["days_gained"] == pytest.approx(res["days_at_recommended"] - res["days_left"], abs=0.11)


def _image(name):
    from dataset import image_path_for
    return image_path_for(name)


def _ranges_out(bundle, names):
    b = copy.copy(bundle)
    b["feature_ranges"] = {k: ((1e9, 2e9) if k in names else v) for k, v in bundle["feature_ranges"].items()}
    return b


@pytest.mark.dataset
def test_normal_photo_uses_full_model(bundle):
    from predict import predict

    assert predict(_image("T10_d26_385_b_5"), bundle=bundle)["colour_only"] is False


@pytest.mark.dataset
def test_unusual_whole_photo_uses_colour_model(bundle):
    """Texture/contrast out of range but colour in range -> forecast from the colour-only model."""
    from features import FEATURE_NAMES
    from predict import predict

    b = _ranges_out(bundle, set(FEATURE_NAMES) - set(config.COLOUR_FEATURES))
    res = predict(_image("T10_d26_385_b_5"), bundle=b)
    assert set(res) == FINAL_KEYS
    assert res["colour_only"] is True
    assert 1 <= res["ripening_stage"] <= 5


@pytest.mark.dataset
def test_unusual_flesh_coloured_photo_asks_for_whole_fruit(bundle):
    """Palest dataset fruit, forced out of range: pale flesh-coloured photo -> ask for a whole fruit."""
    from features import FEATURE_NAMES
    from predict import predict

    res = predict(_image("T10_d01_128_a_1"), bundle=_ranges_out(bundle, set(FEATURE_NAMES)))
    assert res == {"error": config.ERR_PALE}


@pytest.mark.dataset
def test_colour_also_out_of_range_is_error(bundle):
    from features import FEATURE_NAMES
    from predict import predict

    res = predict(_image("T10_d26_385_b_5"), bundle=_ranges_out(bundle, set(FEATURE_NAMES)))
    assert res == {"error": config.ERR_OOD}


def test_new_messages_verbatim():
    assert config.ERR_PALE == ("Please upload a photo of a whole, uncut avocado. This photo shows pale, "
                               "flesh-coloured areas that KalFresh cannot read reliably.")
    assert config.COLOUR_ONLY_NOTE == "Estimated from skin colour only, as this photo differs from the training photos."


@pytest.mark.dataset
def test_rgba_and_grey_inputs(heldout_image_path, bundle):
    from predict import predict

    img = cv2.imread(heldout_image_path)
    for arr in (cv2.cvtColor(img, cv2.COLOR_BGR2BGRA), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)):
        res = predict(arr, bundle=bundle)
        assert "error" in res or set(res) == FINAL_KEYS


def test_give_as_inputs_never_raise(bundle):
    from predict import predict

    folder = os.path.join(REPO, "give_as_inputs_to_test")
    for name in sorted(os.listdir(folder)):
        res = predict(os.path.join(folder, name), temperature_c=20.0, bundle=bundle)
        assert "error" in res or set(res) == FINAL_KEYS, name


@pytest.mark.dataset
def test_sample_library_two_per_stage_from_heldout():
    from dataset import build_or_load_dataset, get_train_test_split, sample_library

    df = build_or_load_dataset()
    train, test = get_train_test_split(df)
    lib = sample_library(df)
    assert lib.groupby("Ripening Index Classification").size().to_dict() == {s: 2 for s in range(1, 6)}
    assert set(lib["Sample"]) <= set(test["Sample"])
    assert not set(lib["Sample"]) & set(train["Sample"])


@pytest.mark.dataset
def test_cli_sample_requires_group():
    out = subprocess.run([sys.executable, "predict.py", "--sample", "5"], cwd=REPO, capture_output=True, text=True)
    assert out.returncode != 0


@pytest.mark.dataset
def test_cli_file_exact_match():
    out = subprocess.run([sys.executable, "predict.py", "--file", "T20_d01_001_a_1", "--json"],
                         cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert out.returncode == 0, out.stderr
    assert '"ripening_stage"' in out.stdout


@pytest.mark.dataset
@pytest.mark.bundle
def test_days_gained_matches_displayed_numbers(bundle):
    from dataset import image_path_for

    from predict import predict

    res = predict(image_path_for("T20_d01_001_a_1"), temperature_c=20.0, bundle=bundle)
    assert res["days_gained"] == round(res["days_at_recommended"] - res["days_left"], 1)


@pytest.mark.dataset
@pytest.mark.bundle
def test_sample_library_predictions_match_labels(bundle):
    from dataset import build_or_load_dataset, image_path_for, sample_library
    from predict import predict

    lib = sample_library(build_or_load_dataset())
    for _, row in lib.iterrows():
        res = predict(image_path_for(row["File Name"]), temperature_c=20.0, bundle=bundle)
        assert res.get("ripening_stage") == int(row["Ripening Index Classification"]), row["File Name"]


@pytest.mark.dataset
def test_window_follows_stage(bundle):
    """Every stage gives exactly one window, whatever the days left."""
    from dataset import build_or_load_dataset, image_path_for, sample_library
    from predict import predict, sell_window

    lib = sample_library(build_or_load_dataset())
    for temp in (10.0, 20.0, 30.0):
        for _, row in lib.iterrows():
            res = predict(image_path_for(row["File Name"]), temperature_c=temp, bundle=bundle)
            win = sell_window(res["ripeness_group"])
            assert (res["sell_window"], res["action"]) == (win["window"], win["action"]), row["File Name"]


@pytest.mark.dataset
@pytest.mark.parametrize("name", ["avo_1.png", "avo_4.png", "avo_5.jpg"])
def test_clean_whole_fruit_photos_get_forecast(bundle, name):
    """Whole avocados slightly greener/darker than any training fruit are answered by the colour-only model."""
    from predict import predict

    res = predict(os.path.join(REPO, "give_as_inputs_to_test", name), temperature_c=23.0, bundle=bundle)
    assert "error" not in res, res
    assert res["colour_only"] is True


def test_colour_margin_widens_range():
    from predict import widen_ranges

    assert widen_ranges({"a": (0.0, 10.0)}, 0.5) == {"a": (-5.0, 15.0)}


@pytest.mark.dataset
@pytest.mark.parametrize("bgr", [(30, 30, 200), (200, 80, 20)])
def test_non_avocado_colour_is_refused(bundle, bgr):
    from predict import predict

    img = np.full((400, 400, 3), 240, np.uint8)
    cv2.ellipse(img, (200, 200), (120, 160), 0, 0, 360, bgr, -1)
    assert "error" in predict(img, bundle=bundle)
