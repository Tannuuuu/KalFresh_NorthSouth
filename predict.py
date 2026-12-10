"""
predict.py - Run the trained models on one avocado photo.

Given an image (file path or BGR array) and a storage temperature, returns the
predicted ripening stage, days left until end of shelf life, the sell-by window
and its action, and the image features used.
"""

import os
import sys
import json
import argparse
import joblib
import numpy as np
import pandas as pd

from config import EARLY_WARNING_DAYS, RECOMMENDED_STORAGE_C, SELL_WINDOWS, STAGE_NAMES
from features import extract_features, FEATURE_NAMES

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model_bundle.joblib")

STAGE_METADATA = {stage: {"name": name} for stage, name in STAGE_NAMES.items()}


def sell_window(days_left: float) -> dict:
    """Map days left to the sell-by window and its action from config.SELL_WINDOWS."""
    for w in SELL_WINDOWS:
        above = days_left >= w["min_days"] if w["inclusive"] else days_left > w["min_days"]
        if above:
            return {"window": w["window"], "action": w["action"]}
    raise ValueError(f"No sell window for days_left={days_left}")


def get_fefo_action(days_left: float) -> dict:
    """FEFO action for a fruit: depends only on its sell-by window."""
    return sell_window(days_left)


def early_warning(stage: int, days_left: float) -> tuple:
    """Return (flag, text): fruit that looks unripe but is forecast to end shelf life soon."""
    flag = bool(stage <= 2 and days_left <= EARLY_WARNING_DAYS)
    text = f"Looks unripe, but forecast to reach end of shelf life within {days_left:.1f} days."
    return flag, text


def predict(
    image_input,
    model_bundle_path: str = MODEL_PATH,
    temperature_c: float = 20.0,
) -> dict:
    """
    Run the prediction pipeline on a single image (file path or numpy BGR array)
    at the given storage temperature.
    """
    if not os.path.exists(model_bundle_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_bundle_path}. Please run `python train.py` first."
        )

    bundle = joblib.load(model_bundle_path)
    stage_clf = bundle['stage_clf']
    rsl_reg = bundle['rsl_reg']
    temp_rsl_reg = bundle.get('temp_rsl_reg', None)
    deg_reg = bundle['deg_reg']
    quality_reg = bundle.get('quality_reg', None)

    extracted = extract_features(image_input, bundle['feature_refs'])
    if not extracted["ok"]:
        return {"error": "Fruit not found in image"}
    feats_dict = extracted["features"]
    feat_df = pd.DataFrame([feats_dict])[FEATURE_NAMES]

    pred_stage = int(stage_clf.predict(feat_df)[0])
    pred_rsl = float(np.clip(rsl_reg.predict(feat_df)[0], 0.0, None))
    pred_deg = float(np.clip(deg_reg.predict(feat_df)[0], 0.0, 100.0))
    if quality_reg is not None:
        pred_qual = float(np.clip(quality_reg.predict(feat_df)[0], 0.0, 100.0))
    else:
        pred_qual = float(np.clip(100.0 - pred_deg, 0.0, 100.0))

    is_overripe = (pred_stage == 5) or (pred_qual <= 10.0)
    rec_temp = RECOMMENDED_STORAGE_C

    if is_overripe:
        current_rsl = 0.0
        recommended_rsl = 0.0
        additional_days = 0.0
        recommendation_note = (
            "Predicted overripe (Stage 5). Cold storage will not add shelf life."
        )
    else:
        if temp_rsl_reg is not None:
            feat_rec = feat_df.copy()
            feat_rec['storage_temp'] = rec_temp
            recommended_rsl = float(np.clip(temp_rsl_reg.predict(feat_rec)[0], 0.0, None))

            feat_curr = feat_df.copy()
            clamped_temp = float(np.clip(temperature_c, 10.0, 23.0))
            feat_curr['storage_temp'] = clamped_temp
            base_temp_rsl = float(np.clip(temp_rsl_reg.predict(feat_curr)[0], 0.0, None))

            if temperature_c > 23.0:
                q10_factor = 2.0 ** ((temperature_c - 23.0) / 10.0)
                current_rsl = max(0.5, base_temp_rsl / q10_factor)
            elif temperature_c < 10.0:
                current_rsl = base_temp_rsl * 1.10
            else:
                current_rsl = base_temp_rsl
        else:
            current_rsl = pred_rsl * (2.0 ** (-(temperature_c - 15.0) / 10.0))
            recommended_rsl = pred_rsl * (2.0 ** (-(rec_temp - 15.0) / 10.0))

        current_rsl = round(float(np.clip(current_rsl, 0.0, 25.0)), 1)
        recommended_rsl = round(float(np.clip(recommended_rsl, current_rsl, 25.0)), 1)
        additional_days = round(max(0.0, recommended_rsl - current_rsl), 1)

        if temperature_c <= 10.5:
            recommendation_note = "Already at or below the recommended 10 °C."
            additional_days = 0.0
        elif additional_days > 0:
            recommendation_note = (
                f"Moving the fruit from {temperature_c:.1f} °C to the recommended 10.0 °C "
                f"is estimated to add {additional_days:.1f} days of shelf life."
            )
        else:
            recommendation_note = "No additional shelf life is expected from cooler storage."

    window = get_fefo_action(current_rsl)
    warn_flag, warn_text = early_warning(pred_stage, current_rsl)

    result = {
        "image_path": image_input if isinstance(image_input, str) else "uploaded_image",
        "ripening_stage": pred_stage,
        "ripening_stage_name": STAGE_NAMES[pred_stage],
        "days_left": current_rsl,
        "sell_window": window["window"],
        "action": window["action"],
        "early_warning": warn_flag,
        "early_warning_text": warn_text,
        "quality_score_pct": round(pred_qual, 1),
        "internal_degradation_index_pct": round(pred_deg, 1),
        "warnings": list(extracted["warnings"]),
        "storage_analysis": {
            "current_conditions": {
                "temperature_c": round(float(temperature_c), 1),
                "estimated_rsl_days": current_rsl,
                "is_out_of_dataset_range": bool(temperature_c < 10.0 or temperature_c > 23.0),
                "range_explanation": (
                    f"Current temperature ({temperature_c:.1f} °C) is outside the tested range (10–23 °C); "
                    f"the estimate is extrapolated."
                    if (temperature_c < 10.0 or temperature_c > 23.0) else
                    "Current temperature is within the tested range (10–23 °C)."
                )
            },
            "recommended_conditions": {
                "temperature_c": rec_temp,
                "estimated_rsl_days": recommended_rsl,
                "additional_days_gained": additional_days,
                "recommendation_summary": recommendation_note,
            }
        },
        "cv_biomarkers": {
            "cie_lightness_L": round(feats_dict['l_mean'], 1),
            "cie_chromaticity_a": round(feats_dict['a_mean'], 1),
            "delta_e_color_drift": round(feats_dict['delta_e'], 1),
            "excess_green_chlorophyll": round(feats_dict['exg'], 3),
            "excess_red_browning": round(feats_dict['exr'], 3),
            "browning_ratio": round(feats_dict['browning_ratio'], 3),
            "dark_skin_pct": round(feats_dict['dark_skin_pct'], 1),
            "texture_energy": round(feats_dict['glcm_energy'], 4),
            "surface_roughness_laplacian": round(feats_dict['laplacian_var'], 1)
        }
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Predict avocado ripening stage and days of shelf life left from a photo"
    )
    parser.add_argument("--image", type=str, help="Path to input produce image")
    parser.add_argument("--sample", type=int, help="Sample avocado ID from dataset to test")
    parser.add_argument("--temp", type=float, default=20.0, help="Current storage temperature in °C")
    parser.add_argument("--json", action="store_true", help="Output results in raw JSON format")
    args = parser.parse_args()

    image_path = args.image

    if image_path is None and args.sample is not None:
        dataset_dir = os.path.join(os.path.dirname(__file__), "Hass Avocado Ripening Photographic Dataset", "Avocado Ripening Dataset")
        files = [f for f in os.listdir(dataset_dir) if f"_{args.sample:03d}_" in f and f.endswith(".jpg")]
        if not files:
            print(f"Error: No images found for sample {args.sample}")
            sys.exit(1)
        image_path = os.path.join(dataset_dir, sorted(files)[0])
        print(f"Testing sample {args.sample}: using image {image_path}")

    if image_path is None:
        dataset_dir = os.path.join(os.path.dirname(__file__), "Hass Avocado Ripening Photographic Dataset", "Avocado Ripening Dataset")
        if os.path.exists(dataset_dir):
            files = [f for f in os.listdir(dataset_dir) if f.endswith(".jpg")]
            if files:
                image_path = os.path.join(dataset_dir, sorted(files)[0])
                print(f"No image specified. Using default sample image:\n  {image_path}\n")
        else:
            test_dir = os.path.join(os.path.dirname(__file__), "give_as_inputs_to_test")
            if os.path.exists(test_dir):
                files = [f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                if files:
                    image_path = os.path.join(test_dir, sorted(files)[0])
                    print(f"No image specified. Using default sample image:\n  {image_path}\n")

    if not image_path or not os.path.exists(image_path):
        print("Error: Please provide a valid image path via --image <path>.")
        sys.exit(1)

    res = predict(image_path, temperature_c=args.temp)
    if "error" in res:
        print(f"Error: {res['error']}")
        sys.exit(1)

    if args.json:
        print(json.dumps(res, indent=2))
        return

    print("=" * 68)
    print(" AVOCADO RIPENING AND SHELF-LIFE REPORT")
    print("=" * 68)
    for w in res['warnings']:
        print(f"WARNING: {w}")
    print(f"Image:             {os.path.basename(res['image_path'])}")
    print(f"Ripening Stage:    Stage {res['ripening_stage']} - {res['ripening_stage_name']}")
    print(f"Days Left:         {res['days_left']} days (at {args.temp} °C)")
    print(f"Sell-by Window:    {res['sell_window']} - {res['action']}")
    if res['early_warning']:
        print(f"Early Warning:     {res['early_warning_text']}")
    print("-" * 68)
    print(" STORAGE RECOMMENDATION:")
    sa = res['storage_analysis']
    curr = sa['current_conditions']
    rec = sa['recommended_conditions']
    print(f"  Current Storage:     {curr['temperature_c']} °C -> {curr['estimated_rsl_days']} days left")
    print(f"  Recommended Storage: {rec['temperature_c']} °C -> {rec['estimated_rsl_days']} days left")
    print(f"  Days Gained:         +{rec['additional_days_gained']}")
    print(f"  Note:                {rec['recommendation_summary']}")
    print("-" * 68)
    print(" IMAGE FEATURES:")
    for k, v in res['cv_biomarkers'].items():
        print(f"  * {k:<30}: {v}")
    print("=" * 68)


if __name__ == "__main__":
    main()
