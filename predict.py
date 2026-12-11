"""
predict.py - Run the trained models on one avocado photo.

predict(image, temperature_c, bundle) takes a file path or BGR/BGRA/grey array and a
storage temperature (°C) and returns the predicted ripeness group (Unripe, Ripening, Ready/past; from the 5-stage model), the days left until
the end of shelf life at that temperature, the sell-by window and its action, a storage
recommendation, warnings and a few image features - or {"error": "<message>"}.

Days left at temperature T: max(0, pred_ref / Q10 ** ((T - T_REF_C) / 10)), where
pred_ref is the model's prediction at the reference temperature and Q10 was fitted
from the data (see train.py).
"""

import argparse
import hashlib
import json
import os
import sys

import joblib
import pandas as pd

from config import (
    CHILLING_WARNING_C, COLOUR_FEATURES, COLOUR_RANGE_MARGIN, ERR_PALE, FLESH_MAX_FRAC, DEFAULT_TEMPERATURE_C, EARLY_WARNING_DAYS, ERR_NO_FRUIT, ERR_OOD, ERR_TEMP_RANGE,
    GROUP_TEMP_C, HEAT_WARNING_C, MODEL_PATH, OOD_MAX_FEATURES_OUT, RECOMMEND_ALREADY_COLD, RECOMMEND_MOVE,
    GROUP_NAMES, RECOMMENDED_STORAGE_C, SELL_WINDOWS, STAGE_NAMES, STAGE_TO_GROUP, T_REF_C, TEMP_MAX_C, TEMP_MIN_C,
    WARN_CHILL, WARN_HEAT,
)
from features import FEATURE_NAMES, extract_features

# Output feature name -> internal feature name
OUTPUT_FEATURES = {
    "lightness_L": "l_mean",
    "red_green_a": "a_mean",
    "colour_distance_deltaE": "delta_e",
    "excess_green_index": "exg",
    "excess_red_index": "exr",
    "dark_skin_pct": "dark_skin_pct",
    "texture_energy": "glcm_energy",
    "fine_texture_laplacian": "laplacian_var",
}

_BUNDLE_CACHE = {}


def check_bundle(bundle: dict) -> dict:
    """Raise ValueError if the bundle was trained on different features than this code computes."""
    if list(bundle.get("feature_names", [])) != list(FEATURE_NAMES):
        raise ValueError(
            "Model bundle feature names do not match features.FEATURE_NAMES; retrain with `python train.py`."
        )
    if list(bundle.get("colour_feature_names", [])) != list(COLOUR_FEATURES):
        raise ValueError("Model bundle has no colour-only model matching config.COLOUR_FEATURES; retrain.")
    return bundle


def bundle_hash_path(path: str) -> str:
    """models/model_bundle.joblib -> models/model_bundle.sha256"""
    return os.path.splitext(path)[0] + ".sha256"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle_file(path: str) -> None:
    """Raise RuntimeError unless the file's SHA-256 matches the stored hash next to it."""
    hash_file = bundle_hash_path(path)
    if not os.path.exists(hash_file):
        raise RuntimeError(f"No SHA-256 file for the model bundle ({hash_file}); refusing to load it.")
    with open(hash_file, encoding="utf-8") as f:
        expected = f.read().split()[0].lower()
    if file_sha256(path) != expected:
        raise RuntimeError("Model bundle SHA-256 does not match models/model_bundle.sha256; refusing to load it.")


def load_bundle(path: str = MODEL_PATH) -> dict:
    """Load the local model bundle once per process (cached by path), after checking its SHA-256.
    Bundles are only ever loaded from this repository's models/ folder, never from an upload or URL."""
    if path not in _BUNDLE_CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Trained model not found at {path}. Run `python train.py` first.")
        verify_bundle_file(path)
        _BUNDLE_CACHE[path] = check_bundle(joblib.load(path))
    return _BUNDLE_CACHE[path]


def ripeness_group(stage: int) -> int:
    """Ripeness group (1 Unripe, 2 Ripening, 3 Ready/past) for a predicted stage."""
    if stage not in STAGE_TO_GROUP:
        raise ValueError(f"No ripeness group for stage={stage}")
    return STAGE_TO_GROUP[stage]


def sell_window(group: int) -> dict:
    """Sell-by window and action for a ripeness group (config.SELL_WINDOWS)."""
    for w in SELL_WINDOWS:
        if w["group"] == group:
            return {"window": w["window"], "action": w["action"]}
    raise ValueError(f"No sell window for group={group}")


def get_fefo_action(group: int) -> dict:
    """FEFO action for a fruit: depends only on its ripeness group."""
    return sell_window(group)


def early_warning(stage: int, days_left: float) -> tuple:
    """Return (flag, text): fruit that looks unripe but is forecast to end shelf life soon."""
    flag = bool(stage <= 2 and days_left <= EARLY_WARNING_DAYS)
    text = f"Looks unripe, but forecast to reach end of shelf life within {days_left:.1f} days."
    return flag, text


def shelf_life_at_temp(pred_ref: float, temp_c: float, q10: float, t_ref_c: float = T_REF_C) -> float:
    """Days left at temp_c from the prediction at the reference temperature (unrounded)."""
    return max(0.0, pred_ref / q10 ** ((temp_c - t_ref_c) / 10.0))


def temperature_warnings(temp_c: float) -> list:
    """Warnings only below 10 °C (chilling) and above 40 °C (heat)."""
    warnings = []
    if temp_c > HEAT_WARNING_C:
        warnings.append(WARN_HEAT)
    if temp_c < CHILLING_WARNING_C:
        warnings.append(WARN_CHILL)
    return warnings


def widen_ranges(ranges: dict, margin: float) -> dict:
    """Extend each (low, high) by `margin` times its width on both sides."""
    return {f: (lo - margin * (hi - lo), hi + margin * (hi - lo)) for f, (lo, hi) in ranges.items()}


def count_out_of_range(features: dict, ranges: dict) -> int:
    """Number of features outside the training percentile range."""
    return sum(not (lo <= features[f] <= hi) for f, (lo, hi) in ranges.items())


def predict(image_input, temperature_c: float = DEFAULT_TEMPERATURE_C, bundle: dict = None,
            normalise_colour: bool = True) -> dict:
    """Run the pipeline on one image. Returns the result dict or {"error": message}."""
    temperature_c = float(temperature_c)
    if not TEMP_MIN_C <= temperature_c <= TEMP_MAX_C:
        return {"error": ERR_TEMP_RANGE}
    bundle = check_bundle(bundle) if bundle is not None else load_bundle()

    extracted = extract_features(image_input, bundle["feature_refs"], normalise=normalise_colour)
    if not extracted["ok"]:
        return {"error": ERR_NO_FRUIT}
    feats = extracted["features"]
    ranges = bundle["feature_ranges"]
    colour_only = count_out_of_range(feats, ranges) > OOD_MAX_FEATURES_OUT
    if colour_only:
        # Unusual photo: pale flesh-like areas are refused; otherwise use the colour-only model
        # when the colour features are within the (widened) training range.
        if extracted["flesh_share"] > FLESH_MAX_FRAC:
            return {"error": ERR_PALE}
        names = bundle["colour_feature_names"]
        colour_ranges = widen_ranges({f: ranges[f] for f in names}, COLOUR_RANGE_MARGIN)
        if count_out_of_range({f: feats[f] for f in names}, colour_ranges) > OOD_MAX_FEATURES_OUT:
            return {"error": ERR_OOD}
        stage_model, rsl_model = bundle["colour_stage_model"], bundle["colour_rsl_ref_reg"]
    else:
        names, stage_model, rsl_model = FEATURE_NAMES, bundle["stage_model"], bundle["rsl_ref_reg"]

    feat_df = pd.DataFrame([feats])[list(names)]
    stage = int(stage_model.predict(feat_df)[0])
    pred_ref = float(rsl_model.predict(feat_df)[0])
    q10, t_ref = bundle["q10"], bundle["t_ref_c"]

    # Round once for output; days gained is the difference of the shown numbers.
    days_out = round(shelf_life_at_temp(pred_ref, temperature_c, q10, t_ref), 1)
    if temperature_c > RECOMMENDED_STORAGE_C:
        rec_temp = RECOMMENDED_STORAGE_C
        days_rec = round(shelf_life_at_temp(pred_ref, rec_temp, q10, t_ref), 1)
        gain = round(days_rec - days_out, 1)
        rec_text = RECOMMEND_MOVE.format(temp=temperature_c, rec=rec_temp, gain=gain)
    else:
        # Already cold-stored: warming to 10 °C would shorten life, so keep the current temperature.
        rec_temp, days_rec, gain = float(temperature_c), days_out, 0.0
        rec_text = RECOMMEND_ALREADY_COLD

    group = ripeness_group(stage)
    window = sell_window(group)
    warn_flag, warn_text = early_warning(stage, days_out)
    return {
        "image_path": image_input if isinstance(image_input, str) else "uploaded_image",
        "ripening_stage": stage,
        "ripening_stage_name": STAGE_NAMES[stage],
        "ripeness_group": group,
        "ripeness_group_name": GROUP_NAMES[group],
        "days_left": days_out,
        "temperature_c": round(temperature_c, 1),
        "sell_window": window["window"],
        "action": window["action"],
        "early_warning": warn_flag,
        "early_warning_text": warn_text,
        "recommended_storage_c": rec_temp,
        "days_at_recommended": days_rec,
        "days_gained": gain,
        "recommendation_text": rec_text,
        "warnings": temperature_warnings(temperature_c) + list(extracted["warnings"]),
        "colour_only": colour_only,
        "features": {out: round(float(feats[src]), 3) for out, src in OUTPUT_FEATURES.items()},
    }


def _dataset_image(file_name: str) -> str:
    from dataset import image_path_for

    path = image_path_for(file_name)
    if not os.path.exists(path):
        sys.exit(f"Error: no dataset image named {file_name}")
    return path


def _sample_image(sample: int, group: str) -> str:
    from dataset import IMAGE_DIR

    tag = f"_{sample:03d}_"
    files = sorted(f for f in os.listdir(IMAGE_DIR) if f.startswith(f"{group}_") and tag in f and f.endswith(".jpg"))
    if not files:
        sys.exit(f"Error: no images for sample {sample} in group {group}")
    return os.path.join(IMAGE_DIR, files[0])


def main():
    parser = argparse.ArgumentParser(description="Predict avocado ripening stage and days of shelf life left")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="Path to an avocado photo")
    src.add_argument("--sample", type=int, help="Dataset fruit number (needs --group)")
    src.add_argument("--file", type=str, help="Dataset `File Name`, e.g. T20_d01_001_a_1 (exact match)")
    parser.add_argument("--group", choices=sorted(GROUP_TEMP_C), help="Storage group for --sample")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE_C, help="Storage temperature in °C")
    parser.add_argument("--json", action="store_true", help="Print the raw JSON result")
    args = parser.parse_args()

    if args.sample is not None:
        if args.group is None:
            parser.error("--sample requires --group {T10,T20,Tam}")
        image_path = _sample_image(args.sample, args.group)
    elif args.file is not None:
        image_path = _dataset_image(args.file)
    else:
        image_path = args.image
        if not os.path.exists(image_path):
            sys.exit(f"Error: image not found: {image_path}")

    res = predict(image_path, temperature_c=args.temp)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        sys.exit(1 if "error" in res else 0)
    if "error" in res:
        sys.exit(f"Error: {res['error']}")

    for w in res["warnings"]:
        print(f"WARNING: {w}")
    print("=" * 68)
    print(" AVOCADO RIPENING AND SHELF-LIFE REPORT")
    print("=" * 68)
    print(f"Image:             {os.path.basename(res['image_path'])}")
    print(f"Ripeness:          {res['ripeness_group_name']}")
    print(f"Days left:         {res['days_left']} days at {res['temperature_c']} °C")
    print(f"Sell-by window:    {res['sell_window']} - {res['action']}")
    if res["early_warning"]:
        print(f"Early warning:     {res['early_warning_text']}")
    print("-" * 68)
    print(f"At {res['recommended_storage_c']} °C:          {res['days_at_recommended']} days (+{res['days_gained']})")
    print(f"Recommendation:    {res['recommendation_text']}")
    print("-" * 68)
    for k, v in res["features"].items():
        print(f"  {k:<24}: {v}")
    print("=" * 68)


if __name__ == "__main__":
    main()
