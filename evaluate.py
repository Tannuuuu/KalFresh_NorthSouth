"""
evaluate.py - Metrics for the trained models on the held-out fruit.

evaluate_raw: models applied to the cached held-out features.
evaluate_pipeline: predict() run on every held-out photo, exactly as the app does.
Run: python evaluate.py
"""

import os
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from config import GROUP_TEMP_C, MODEL_PATH, STAGE_NAMES
from dataset import build_or_load_dataset, get_train_test_split, image_path_for, labelled
from features import FEATURE_NAMES
from predict import shelf_life_at_temp


def heldout() -> pd.DataFrame:
    _, test_df = get_train_test_split(build_or_load_dataset())
    return labelled(test_df)


def evaluate_system() -> dict:
    """Print raw-model metrics on the held-out split."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}. Run `python train.py` first.")
    bundle = joblib.load(MODEL_PATH)
    test_df = heldout()
    X = test_df[FEATURE_NAMES]
    y = test_df['Ripening Index Classification'].to_numpy()
    pred = bundle['stage_model'].predict(X)
    ref = bundle['rsl_ref_reg'].predict(X)
    days = np.array([shelf_life_at_temp(r, t, bundle['q10']) for r, t in zip(ref, test_df['storage_temp'])])
    err = days - test_df['RSL'].to_numpy()

    names = [f"{s}-{n}" for s, n in STAGE_NAMES.items()]
    print("=" * 72)
    print(" KALFRESH EVALUATION (held-out fruit, raw models)")
    print("=" * 72)
    print(f"  Q10 (from bundle):          {bundle['q10']:.3f}")
    print(f"  Exact stage accuracy:       {np.mean(pred == y) * 100:.2f}%")
    print(f"  Within ±1 stage:            {np.mean(np.abs(pred - y) <= 1) * 100:.2f}%")
    print(f"  Stage MAE:                  {np.mean(np.abs(pred - y)):.3f}")
    print(f"  Macro F1:                   {f1_score(y, pred, average='macro'):.4f}")
    print(f"  Days-left MAE:              {np.mean(np.abs(err)):.2f} days")
    print(f"  Days-left RMSE:             {np.sqrt(np.mean(err ** 2)):.2f} days")
    print(classification_report(y, pred, labels=list(STAGE_NAMES), target_names=names, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred, labels=list(STAGE_NAMES))
    print("Confusion matrix (rows: actual, cols: predicted):")
    print(pd.DataFrame(cm, index=names, columns=names).to_string())
    return {"stage_accuracy": float(np.mean(pred == y)), "days_left_mae": float(np.mean(np.abs(err)))}


def evaluate_pipeline(rows: pd.DataFrame = None, bundle: dict = None, n_jobs: int = 8) -> dict:
    """
    Run predict() on every row exactly as the app does (image + storage-group temperature).
    Photos predict() refuses (error result) are counted in n_rejected; metrics use the rest.
    Returns n_images, n_answered, n_rejected, stage_accuracy, stage_mae, days_left_mae,
    days_left_rmse and a per-image DataFrame.
    """
    from predict import predict

    if rows is None:
        rows = heldout()

    def _run(row):
        res = predict(image_path_for(row["File Name"]), temperature_c=GROUP_TEMP_C[row["Storage Group"]],
                      bundle=bundle)
        ok = "error" not in res
        return {
            "File Name": row["File Name"],
            "Sample": row["Sample"],
            "Storage Group": row["Storage Group"],
            "Day of Experiment": row["Day of Experiment"],
            "true_stage": int(row["Ripening Index Classification"]),
            "pred_stage": res["ripening_stage"] if ok else np.nan,
            "true_days": float(row["RSL"]),
            "pred_days": res["days_left"] if ok else np.nan,
            "error": res.get("error"),
        }

    records = [r for _, r in rows.iterrows()]
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        per_image = pd.DataFrame(list(ex.map(_run, records)))
    ans = per_image[per_image["error"].isna()]
    err = ans["pred_days"] - ans["true_days"]
    return {
        "n_images": len(per_image),
        "n_answered": len(ans),
        "n_rejected": int(per_image["error"].notna().sum()),
        "stage_accuracy": float((ans["pred_stage"] == ans["true_stage"]).mean()) if len(ans) else float("nan"),
        "stage_mae": float((ans["pred_stage"] - ans["true_stage"]).abs().mean()) if len(ans) else float("nan"),
        "days_left_mae": float(err.abs().mean()) if len(ans) else float("nan"),
        "days_left_rmse": float(np.sqrt((err ** 2).mean())) if len(ans) else float("nan"),
        "per_image": per_image,
    }


def evaluate_raw(bundle: dict = None, rows: pd.DataFrame = None) -> dict:
    """Stage accuracy of the stage model on cached features (default: held-out), without predict()."""
    bundle = bundle or joblib.load(MODEL_PATH)
    test_df = heldout() if rows is None else rows
    pred = bundle['stage_model'].predict(test_df[FEATURE_NAMES])
    y = test_df['Ripening Index Classification'].to_numpy()
    return {
        "n_images": len(test_df),
        "stage_accuracy": float(np.mean(pred == y)),
        "stage_mae": float(np.mean(np.abs(pred - y))),
    }


def print_pipeline_summary() -> dict:
    """Print full-pipeline vs raw-model stage accuracy on the same answered held-out photos."""
    test_df = heldout()
    pipe = evaluate_pipeline(test_df)
    answered = set(pipe["per_image"].loc[pipe["per_image"]["error"].isna(), "File Name"])
    raw = evaluate_raw(rows=test_df[test_df["File Name"].isin(answered)])
    raw_all = evaluate_raw(rows=test_df)
    print("\n--- PIPELINE (predict()) VS RAW MODEL, HELD-OUT SPLIT ---")
    print(f"  Images:                     {pipe['n_images']} ({pipe['n_rejected']} refused by predict())")
    print(f"  Raw model stage accuracy:   {raw['stage_accuracy'] * 100:.2f}% (same {raw['n_images']} photos)")
    print(f"  predict() stage accuracy:   {pipe['stage_accuracy'] * 100:.2f}%")
    print(f"  Raw model, all photos:      {raw_all['stage_accuracy'] * 100:.2f}%")
    print(f"  predict() stage MAE:        {pipe['stage_mae']:.3f}")
    print(f"  predict() days-left MAE:    {pipe['days_left_mae']:.2f} days")
    return {"raw": raw, "raw_all": raw_all, "pipeline": {k: v for k, v in pipe.items() if k != "per_image"}}


if __name__ == "__main__":
    evaluate_system()
    print_pipeline_summary()
