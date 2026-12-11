"""
evaluate.py - All reported metrics, computed through predict() where a photo is involved.

Writes reports/metrics.json and reports/metrics.md:
- grouped 5-fold CV by fruit (stage accuracy, stage MAE, quadratic weighted kappa,
  days-left MAE/RMSE at each photo's storage temperature), mean ± std
- leave-one-storage-group-out days-left MAE
- baselines on the same folds and target: date-only, hue-only, KalFresh
- per fruit-day results (sides a and b averaged) next to per-photo results
- Stage 1-2 photos: days-left MAE and share of fruit whose end-of-life day is
  predicted within ±EOL_TOLERANCE_DAYS
- FEFO vs FIFO day-by-day simulation on held-out fruit
- perceptibility: ΔE between each fruit's last Stage 1 and first Stage 2 photo day
- colour robustness: brightness and colour-temperature shifts, with and without
  colour normalisation
Run: python evaluate.py
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from config import (
    EARLY_STAGES, EOL_TOLERANCE_DAYS, GROUP_TEMP_C, JND_DELTA_E, LGBM_RSL_PARAMS,
    MODEL_PATH, N_FOLDS, REPORTS_DIR, ROBUST_BRIGHTNESS, ROBUST_COLOUR_TEMP, SIM_ARRIVALS_PER_DAY,
    SIM_DAYS, SIM_DEMAND_PER_DAY, SIM_SEEDS, STAGE_NAMES, STAGE_TO_GROUP,
)
from dataset import build_or_load_dataset, get_train_test_split, image_path_for, labelled, load_feature_refs
from features import FEATURE_NAMES
from ordinal import fit_grouped_early_stopping
from predict import load_bundle, predict, shelf_life_at_temp
from train import fit_q10, train_bundle


def heldout() -> pd.DataFrame:
    _, test_df = get_train_test_split(build_or_load_dataset())
    return labelled(test_df)


def evaluate_system() -> dict:
    """Print raw-model metrics on the held-out split."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}. Run `python train.py` first.")
    bundle = load_bundle(MODEL_PATH)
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


def evaluate_pipeline(rows: pd.DataFrame = None, bundle: dict = None, n_jobs: int = 8,
                      normalise_colour: bool = True, transform=None) -> dict:
    """
    Run predict() on every row exactly as the app does (image + storage-group temperature).
    Photos predict() refuses (error result) are counted in n_rejected; metrics use the rest.
    transform: optional function applied to each loaded BGR photo before predict().
    Returns n_images, n_answered, n_rejected, stage_accuracy, stage_mae, days_left_mae,
    days_left_rmse and a per-image DataFrame.
    """
    if rows is None:
        rows = heldout()

    def _run(row):
        image = image_path_for(row["File Name"])
        if transform is not None:
            image = transform(cv2.imread(image))
        res = predict(image, temperature_c=GROUP_TEMP_C[row["Storage Group"]], bundle=bundle,
                      normalise_colour=normalise_colour)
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
    return {**summarise(per_image), "per_image": per_image}


def summarise(per_image: pd.DataFrame) -> dict:
    """Metrics over the photos predict() answered."""
    ans = per_image[per_image["error"].isna()]
    err = ans["pred_days"] - ans["true_days"]
    return {
        "n_images": len(per_image),
        "n_answered": len(ans),
        "n_rejected": int(per_image["error"].notna().sum()),
        "stage_accuracy": float((ans["pred_stage"] == ans["true_stage"]).mean()) if len(ans) else float("nan"),
        "stage_mae": float((ans["pred_stage"] - ans["true_stage"]).abs().mean()) if len(ans) else float("nan"),
        "within_one_stage": float(((ans["pred_stage"] - ans["true_stage"]).abs() <= 1).mean())
        if len(ans) else float("nan"),
        "group_accuracy": float((ans["pred_stage"].map(STAGE_TO_GROUP) == ans["true_stage"].map(STAGE_TO_GROUP)).mean())
        if len(ans) else float("nan"),
        "days_left_mae": float(err.abs().mean()) if len(ans) else float("nan"),
        "days_left_rmse": float(np.sqrt((err ** 2).mean())) if len(ans) else float("nan"),
        "qwk": float(cohen_kappa_score(ans["true_stage"], ans["pred_stage"].astype(int), weights="quadratic"))
        if len(ans) else float("nan"),
    }


def evaluate_raw(bundle: dict = None, rows: pd.DataFrame = None) -> dict:
    """Stage accuracy of the stage model on cached features (default: held-out), without predict()."""
    bundle = bundle or load_bundle(MODEL_PATH)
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


# ---------------------------------------------------------------------------
# Cross-validation, leave-one-group-out, baselines
# ---------------------------------------------------------------------------
def _fold_bundle(train_rows: pd.DataFrame, refs: dict) -> dict:
    fruit = train_rows.drop_duplicates('Sample')[['Storage Group', 'End_Of_Life_Day']]
    return train_bundle(train_rows, refs, fit_q10(fruit, GROUP_TEMP_C))


def _mean_std(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "folds": [float(x) for x in v]}


def _baseline_predictions(train_rows: pd.DataFrame, test_rows: pd.DataFrame, cols: list) -> np.ndarray:
    """LightGBM on `cols` (no image model) predicting days left at the photo's storage temperature."""
    model = fit_grouped_early_stopping(LGBMRegressor, LGBM_RSL_PARAMS, train_rows[cols],
                                       train_rows['RSL'].to_numpy(), train_rows['Sample'].to_numpy())
    return np.clip(model.predict(test_rows[cols]), 0, None)


BASELINES = {"date_only": ['Day of Experiment', 'storage_temp'], "hue_only": ['h_mean', 'storage_temp']}


def grouped_cv(df: pd.DataFrame, refs: dict) -> tuple:
    """5-fold GroupKFold by fruit on all labelled photos. Returns (summary, out-of-fold per-photo table)."""
    folds, oof = [], []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df['Sample'])):
        train_rows, test_rows = df.iloc[tr], df.iloc[te]
        res = evaluate_pipeline(test_rows, bundle=_fold_bundle(train_rows, refs))
        per = res["per_image"].assign(fold=k)
        for name, cols in BASELINES.items():
            per[f"{name}_days"] = _baseline_predictions(train_rows, test_rows, cols)
        per["h_mean"] = test_rows["h_mean"].to_numpy()
        folds.append(summarise(per))
        oof.append(per)
        print(f"  CV fold {k + 1}/{N_FOLDS}: stage acc {folds[-1]['stage_accuracy'] * 100:.2f}%, "
              f"days MAE {folds[-1]['days_left_mae']:.2f}")
    summary = {m: _mean_std([f[m] for f in folds])
               for m in ["group_accuracy", "stage_accuracy", "within_one_stage", "stage_mae", "qwk", "days_left_mae",
                       "days_left_rmse"]}
    summary["n_rejected_total"] = int(sum(f["n_rejected"] for f in folds))
    summary["n_images_total"] = int(sum(f["n_images"] for f in folds))
    return summary, pd.concat(oof, ignore_index=True)


def leave_one_group_out(df: pd.DataFrame, refs: dict) -> dict:
    """Train on two storage groups, test on the third."""
    out = {}
    for g in GROUP_TEMP_C:
        train_rows, test_rows = df[df['Storage Group'] != g], df[df['Storage Group'] == g]
        res = summarise(evaluate_pipeline(test_rows, bundle=_fold_bundle(train_rows, refs))["per_image"])
        out[g] = {"days_left_mae": res["days_left_mae"], "stage_accuracy": res["stage_accuracy"],
                  "n_answered": res["n_answered"], "n_rejected": res["n_rejected"]}
        print(f"  Held-out group {g}: days MAE {res['days_left_mae']:.2f}")
    return out


def baselines(oof: pd.DataFrame) -> dict:
    """Days-left MAE for each method on the same photos (those predict() answered)."""
    ans = oof[oof["error"].isna()]
    early = ans[ans["true_stage"].isin(EARLY_STAGES)]
    methods = {"KalFresh": "pred_days", "date_only": "date_only_days", "hue_only": "hue_only_days"}
    out = {}
    for name, col in methods.items():
        out[name] = {
            "days_left_mae_all": float((ans[col] - ans["true_days"]).abs().mean()),
            "days_left_mae_stage_1_2": float((early[col] - early["true_days"]).abs().mean()),
        }
    out["n_photos"] = len(ans)
    out["n_photos_stage_1_2"] = len(early)
    out["kalfresh_beats_date_only"] = out["KalFresh"]["days_left_mae_all"] < out["date_only"]["days_left_mae_all"]
    return out


def fruit_day_results(oof: pd.DataFrame) -> dict:
    """Average predictions over sides a and b of each fruit-day; compare with per-photo results."""
    ans = oof[oof["error"].isna()]
    day = ans.groupby(["Sample", "Day of Experiment"]).agg(
        true_stage=("true_stage", "first"), pred_stage=("pred_stage", "mean"),
        true_days=("true_days", "first"), pred_days=("pred_days", "mean")).reset_index()
    day["pred_stage_r"] = np.clip(np.round(day["pred_stage"]), 1, 5)
    return {
        "per_photo": {"stage_accuracy": float((ans["pred_stage"] == ans["true_stage"]).mean()),
                      "days_left_mae": float((ans["pred_days"] - ans["true_days"]).abs().mean()), "n": len(ans)},
        "per_fruit_day": {"stage_accuracy": float((day["pred_stage_r"] == day["true_stage"]).mean()),
                          "days_left_mae": float((day["pred_days"] - day["true_days"]).abs().mean()), "n": len(day)},
    }


def early_stage_results(oof: pd.DataFrame) -> dict:
    """
    Stage 1-2 photos: days-left MAE, and the share of fruit whose end-of-life day is predicted
    within ±EOL_TOLERANCE_DAYS. A fruit's predicted end-of-life day is the median over its
    Stage 1-2 photos of (photo day + predicted days left).
    """
    ans = oof[oof["error"].isna() & oof["true_stage"].isin(EARLY_STAGES)].copy()
    ans["pred_eol"] = ans["Day of Experiment"] + ans["pred_days"]
    ans["true_eol"] = ans["Day of Experiment"] + ans["true_days"]
    fruit = ans.groupby("Sample").agg(pred_eol=("pred_eol", "median"), true_eol=("true_eol", "first"))
    return {
        "days_left_mae": float((ans["pred_days"] - ans["true_days"]).abs().mean()),
        "n_photos": len(ans),
        "n_fruit": len(fruit),
        "share_fruit_eol_within_tolerance": float(((fruit["pred_eol"] - fruit["true_eol"]).abs()
                                                   <= EOL_TOLERANCE_DAYS).mean()),
    }


# ---------------------------------------------------------------------------
# FEFO vs FIFO simulation
# ---------------------------------------------------------------------------
def _latest_prediction(pred_table: dict, sample, age: int) -> float:
    """Predicted days left at `age`: latest answered photo on or before that day, minus days since."""
    ages = pred_table.get(sample)
    if ages is None:
        return np.inf
    idx = np.searchsorted(ages[0], age, side="right") - 1
    if idx < 0:
        return np.inf
    return float(ages[1][idx] - (age - ages[0][idx]))


def simulate_policy(fruit: pd.DataFrame, preds: pd.DataFrame, policy: str, seed: int,
                    n_days: int = SIM_DAYS, arrivals: int = SIM_ARRIVALS_PER_DAY,
                    demand: int = SIM_DEMAND_PER_DAY) -> dict:
    """
    Day-by-day stock simulation. Each day: fruit whose age reached its End_Of_Life_Day are
    wasted; `arrivals` fruit (random draw from `fruit`, starting at their day 0) arrive;
    `demand` fruit are sold. FIFO sells the oldest arrivals first; FEFO sells the lowest
    predicted days left first (from that fruit's photo on that day). Each fruit counts once.
    preds: columns Sample, age, pred_days (fruit-day predictions).
    """
    rng = np.random.default_rng(seed)
    eol = dict(zip(fruit["Sample"], fruit["End_Of_Life_Day"]))
    table = {s: (g["age"].to_numpy(), g["pred_days"].to_numpy())
             for s, g in preds.sort_values("age").groupby("Sample")}
    ids = fruit["Sample"].to_numpy()
    stock = []  # (arrival_day, sequence, sample)
    seq = arrived = wasted = sold = 0
    for day in range(n_days):
        keep = []
        for item in stock:
            if day - item[0] >= eol[item[2]]:
                wasted += 1
            else:
                keep.append(item)
        stock = keep
        for s in rng.choice(ids, size=arrivals, replace=True):
            stock.append((day, seq, s))
            seq += 1
            arrived += 1
        if policy == "FIFO":
            stock.sort(key=lambda it: (it[0], it[1]))
        elif policy == "FEFO":
            stock.sort(key=lambda it: (_latest_prediction(table, it[2], day - it[0]), it[0], it[1]))
        else:
            raise ValueError(policy)
        n = min(demand, len(stock))
        sold += n
        stock = stock[n:]
    return {"arrived": arrived, "wasted": wasted, "sold": sold, "waste_pct": 100.0 * wasted / arrived}


def fefo_simulation(per_image: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Run both policies over SIM_SEEDS seeds on held-out fruit that reach end of life."""
    ans = per_image[per_image["error"].isna()]
    preds = (ans.groupby(["Sample", "Day of Experiment"])["pred_days"].mean().reset_index()
             .rename(columns={"Day of Experiment": "age"}))
    fruit = test_df.drop_duplicates("Sample")[["Sample", "End_Of_Life_Day"]]
    out = {"n_fruit_in_pool": len(fruit), "seeds": SIM_SEEDS, "days": SIM_DAYS,
           "arrivals_per_day": SIM_ARRIVALS_PER_DAY, "demand_per_day": SIM_DEMAND_PER_DAY}
    for policy in ("FIFO", "FEFO"):
        runs = [simulate_policy(fruit, preds, policy, seed)["waste_pct"] for seed in range(SIM_SEEDS)]
        out[policy] = {"waste_pct_mean": float(np.mean(runs)), "waste_pct_std": float(np.std(runs))}
    fifo, fefo = out["FIFO"]["waste_pct_mean"], out["FEFO"]["waste_pct_mean"]
    out["relative_reduction_pct"] = float(100.0 * (fifo - fefo) / fifo) if fifo else float("nan")
    return out


# ---------------------------------------------------------------------------
# Perceptibility and colour robustness
# ---------------------------------------------------------------------------
def perceptibility(df: pd.DataFrame) -> dict:
    """ΔE (CIELAB, sides averaged per day) between each fruit's last Stage 1 day and first Stage 2 day."""
    day = df.groupby(["Sample", "Day of Experiment"]).agg(
        stage=("Ripening Index Classification", "max"), L=("l_mean", "mean"),
        a=("a_mean", "mean"), b=("b_mean", "mean")).reset_index()
    des = []
    for _, g in day.sort_values("Day of Experiment").groupby("Sample"):
        s1, s2 = g[g["stage"] == 1], g[g["stage"] == 2]
        if len(s1) and len(s2):
            p, q = s1.iloc[-1], s2.iloc[0]
            des.append(float(np.sqrt((p.L - q.L) ** 2 + (p.a - q.a) ** 2 + (p.b - q.b) ** 2)))
    des = np.array(des)
    return {
        "n_fruit": len(des),
        "median": float(np.median(des)),
        "iqr": [float(np.percentile(des, 25)), float(np.percentile(des, 75))],
        "share_below_jnd": float(np.mean(des < JND_DELTA_E)),
        "jnd_delta_e": JND_DELTA_E,
    }


def _perturb(img: np.ndarray, kind: str, factor: float) -> np.ndarray:
    out = img.astype(np.float32)
    if kind == "brightness":
        out *= factor
    else:  # colour temperature: scale blue by factor and red by its mirror
        out[..., 0] *= factor
        out[..., 2] *= 2.0 - factor
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def colour_robustness(test_df: pd.DataFrame, bundle: dict) -> dict:
    """Stage accuracy and days-left MAE on shifted test photos, with and without normalisation."""
    conditions = [("none", 1.0)] + [("brightness", f) for f in ROBUST_BRIGHTNESS] + \
                 [("colour_temperature", f) for f in ROBUST_COLOUR_TEMP]
    out = {}
    for kind, factor in conditions:
        name = f"{kind}_{factor:g}"
        transform = None if kind == "none" else (lambda img, k=kind, f=factor: _perturb(img, k, f))
        out[name] = {}
        for norm in (True, False):
            res = evaluate_pipeline(test_df, bundle=bundle, normalise_colour=norm, transform=transform)
            out[name]["with_normalisation" if norm else "without_normalisation"] = {
                k: res[k] for k in ("stage_accuracy", "days_left_mae", "n_answered", "n_rejected")}
        print(f"  Robustness {name}: done")
    return out


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def _pct(x) -> str:
    return f"{x * 100:.1f} %"


def _ms(d: dict, scale: float = 1.0, fmt: str = "{:.2f}") -> str:
    return f"{fmt.format(d['mean'] * scale)} ± {fmt.format(d['std'] * scale)}"


def render_markdown(m: dict) -> str:
    cv, b, fd, es, sim, pe, rob = (m["grouped_cv"], m["baselines"], m["fruit_day"], m["early_stage"],
                                   m["fefo_simulation"], m["perceptibility"], m["colour_robustness"])
    L = ["# KalFresh metrics", "",
         f"All numbers below were produced by `python evaluate.py` (bundle trained {m['bundle']['trained_at']}, "
         f"Q10 = {m['bundle']['q10']:.3f}). Photo-level results go through `predict()`; photos it refuses are "
         "counted and left out of the error metrics.", "",
         "Colour references (background colour, Stage 1 CIELAB mean, ΔE scale) come from the main training "
         "split and are reused in every fold; the models are retrained per fold.", "",
         f"## Grouped {N_FOLDS}-fold cross-validation (by fruit)", "",
         "| Metric | Mean ± std |", "| :--- | :--- |",
         f"| Ripeness-group accuracy (Unripe 1 · Ripening 2–3 · Ready/past 4–5) | "
         f"{_ms(cv['group_accuracy'], 100, '{:.1f}')} % |",
         f"| Exact stage accuracy (5 stages) | {_ms(cv['stage_accuracy'], 100, '{:.1f}')} % |",
         f"| Within one stage | {_ms(cv['within_one_stage'], 100, '{:.1f}')} % |",
         f"| Stage MAE | {_ms(cv['stage_mae'], 1, '{:.3f}')} |",
         f"| Quadratic weighted kappa | {_ms(cv['qwk'], 1, '{:.3f}')} |",
         f"| Days-left MAE (days) | {_ms(cv['days_left_mae'])} |",
         f"| Days-left RMSE (days) | {_ms(cv['days_left_rmse'])} |", "",
         f"Photos refused by `predict()` across folds: {cv['n_rejected_total']} of {cv['n_images_total']}.", "",
         "## Leave one storage group out", "", "| Held-out group | Days-left MAE (days) | Stage accuracy |",
         "| :--- | :--- | :--- |"]
    L += [f"| {g} ({GROUP_TEMP_C[g]:g} °C) | {v['days_left_mae']:.2f} | {_pct(v['stage_accuracy'])} |"
          for g, v in m["leave_one_group_out"].items()]
    L += ["", "## Baselines (same folds, same target)", "",
          "| Method | Days-left MAE, all photos | Days-left MAE, Stage 1–2 photos |", "| :--- | :--- | :--- |"]
    L += [f"| {n} | {b[n]['days_left_mae_all']:.2f} | {b[n]['days_left_mae_stage_1_2']:.2f} |"
          for n in ("KalFresh", "date_only", "hue_only")]
    L += ["", f"Date-only uses the day of the experiment and the storage temperature (no photo). "
          f"Hue-only uses the circular mean hue and the storage temperature. {b['n_photos']} photos.", "",
          ("KalFresh has a lower days-left MAE than the date-only baseline." if b["kalfresh_beats_date_only"]
           else "**KalFresh does not beat the date-only baseline on days-left MAE.**"), "",
          "## Per photo vs per fruit-day (sides a and b averaged)", "",
          "| Unit | Stage accuracy | Days-left MAE | n |", "| :--- | :--- | :--- | :--- |",
          f"| Photo | {_pct(fd['per_photo']['stage_accuracy'])} | {fd['per_photo']['days_left_mae']:.2f} | {fd['per_photo']['n']} |",
          f"| Fruit-day | {_pct(fd['per_fruit_day']['stage_accuracy'])} | {fd['per_fruit_day']['days_left_mae']:.2f} | {fd['per_fruit_day']['n']} |",
          "", "## Stage 1–2 photos (fruit that still look unripe)", "",
          f"- Days-left MAE: {es['days_left_mae']:.2f} days ({es['n_photos']} photos)",
          f"- Fruit whose end-of-life day is predicted within ±{EOL_TOLERANCE_DAYS:g} days: "
          f"{_pct(es['share_fruit_eol_within_tolerance'])} of {es['n_fruit']} fruit", "",
          "## FEFO vs FIFO simulation (held-out fruit)", "",
          f"{sim['days']} simulated days, {sim['arrivals_per_day']} arrivals and {sim['demand_per_day']} sales per "
          f"day, {sim['seeds']} seeds, pool of {sim['n_fruit_in_pool']} held-out fruit that reach end of life. "
          "A fruit still unsold on its end-of-life day is waste.", "",
          "| Policy | Waste % (mean ± std) |", "| :--- | :--- |",
          f"| FIFO | {sim['FIFO']['waste_pct_mean']:.1f} ± {sim['FIFO']['waste_pct_std']:.1f} |",
          f"| FEFO (KalFresh days left) | {sim['FEFO']['waste_pct_mean']:.1f} ± {sim['FEFO']['waste_pct_std']:.1f} |",
          "", f"Relative waste reduction: {sim['relative_reduction_pct']:.1f} %.", "",
          "## Perceptibility of the Stage 1 → 2 change", "",
          f"ΔE (CIELAB) between each fruit's last Stage 1 day and first Stage 2 day ({pe['n_fruit']} fruit): "
          f"median {pe['median']:.2f}, IQR {pe['iqr'][0]:.2f}–{pe['iqr'][1]:.2f}; "
          f"{_pct(pe['share_below_jnd'])} below the just-noticeable difference ΔE {pe['jnd_delta_e']}.", "",
          "## Colour robustness (held-out photos)", "",
          "| Condition | Stage acc. (norm.) | Days MAE (norm.) | Stage acc. (no norm.) | Days MAE (no norm.) | Refused (norm. / no norm.) |",
          "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for name, v in rob.items():
        w, wo = v["with_normalisation"], v["without_normalisation"]
        L.append(f"| {name} | {_pct(w['stage_accuracy'])} | {w['days_left_mae']:.2f} | "
                 f"{_pct(wo['stage_accuracy'])} | {wo['days_left_mae']:.2f} | {w['n_rejected']} / {wo['n_rejected']} |")
    L += ["", "Brightness factors scale all channels; colour-temperature factors scale blue by the factor and red "
          "by its mirror (e.g. 1.1 → blue × 1.1, red × 0.9).", ""]
    return "\n".join(L)


def write_reports(metrics: dict, markdown: str, out_dir: str = REPORTS_DIR) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(markdown)


def main() -> dict:
    df = build_or_load_dataset()
    data = labelled(df)
    refs = load_feature_refs()
    bundle = load_bundle(MODEL_PATH)
    _, test_df = get_train_test_split(df)
    test_df = labelled(test_df)

    evaluate_system()
    parity = print_pipeline_summary()
    print("\nGrouped CV...")
    cv, oof = grouped_cv(data, refs)
    print("Leave one group out...")
    logo = leave_one_group_out(data, refs)
    print("Held-out pipeline for the simulation...")
    held = evaluate_pipeline(test_df, bundle=bundle)
    print("Colour robustness...")
    rob = colour_robustness(test_df, bundle)

    metrics = {
        "bundle": {"trained_at": bundle["trained_at"], "git_commit": bundle["git_commit"], "q10": bundle["q10"]},
        "heldout_parity": parity,
        "grouped_cv": cv,
        "leave_one_group_out": logo,
        "baselines": baselines(oof),
        "fruit_day": fruit_day_results(oof),
        "early_stage": early_stage_results(oof),
        "fefo_simulation": fefo_simulation(held["per_image"], test_df),
        "perceptibility": perceptibility(data),
        "colour_robustness": rob,
    }
    md = render_markdown(metrics)
    write_reports(metrics, md)
    print("\n" + md)
    return metrics


if __name__ == "__main__":
    main()
