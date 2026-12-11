"""
dataset.py - Build the feature table from the Hass avocado photo dataset.

- Reads the dataset's Excel sheet and computes shelf-life targets per photo
  (end of shelf life = first day at Stage >= END_OF_LIFE_STAGE).
- Splits fruit (`Sample`) into train/test once, over all fruit in the sheet.
- Builds colour references from training photos only (background colour, Stage 1
  CIELAB mean, per-pixel ΔE scale) and saves them to data/feature_refs.json.
- Extracts features for every photo on disk; failures are logged and counted.
Run: python dataset.py
"""

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import (
    COLOUR_MAP_PCT, DELTA_E_HIST_BIN, DELTA_E_HIST_MAX, END_OF_LIFE_STAGE, GROUP_TEMP_C,
    MAX_EXTRACTION_FAIL_FRAC, RANDOM_SEED, STAGE_NAMES, TEST_RATIO,
)
from features import (
    FEATURE_NAMES, background_is_neutral, compute_features, load_image, measure_background,
    normalise_colour, pixel_delta_e, prepare_image, to_lab,
)

log = logging.getLogger("dataset")

DATASET_ROOT = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(DATASET_ROOT, "Hass Avocado Ripening Photographic Dataset", "Avocado Ripening Dataset.xlsx")
IMAGE_DIR = os.path.join(DATASET_ROOT, "Hass Avocado Ripening Photographic Dataset", "Avocado Ripening Dataset")
CACHE_DIR = os.path.join(DATASET_ROOT, "data")
CACHE_FILE = os.path.join(CACHE_DIR, "avocado_features.parquet")
REFS_FILE = os.path.join(CACHE_DIR, "feature_refs.json")
N_WORKERS = os.cpu_count() or 4


def image_path_for(file_name: str) -> str:
    """On-disk path of a dataset photo from its `File Name`."""
    return os.path.join(IMAGE_DIR, f"{file_name}.jpg")


TARGET_COLUMNS = ["End_Of_Life_Day", "RSL", "storage_temp"]


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    End_Of_Life_Day = first day the fruit was seen at Stage >= END_OF_LIFE_STAGE.
    RSL = max(0, End_Of_Life_Day - Day of Experiment); NaN for censored fruit (never
    reached that stage). storage_temp = the storage group's temperature.
    """
    df = df.drop(columns=[c for c in TARGET_COLUMNS if c in df.columns])
    eol = (
        df[df['Ripening Index Classification'] >= END_OF_LIFE_STAGE]
        .groupby('Sample')['Day of Experiment'].min()
        .rename('End_Of_Life_Day')
    )
    df = df.merge(eol, left_on='Sample', right_index=True, how='left')
    df['RSL'] = (df['End_Of_Life_Day'] - df['Day of Experiment']).clip(lower=0)
    df['storage_temp'] = df['Storage Group'].map(GROUP_TEMP_C)
    return df


def censored_counts(df: pd.DataFrame) -> dict:
    """Number of fruit per storage group that never reached END_OF_LIFE_STAGE."""
    fruit = df.drop_duplicates('Sample')
    cens = fruit[fruit['End_Of_Life_Day'].isna()].groupby('Storage Group')['Sample'].nunique()
    return {g: int(cens.get(g, 0)) for g in GROUP_TEMP_C}


def compute_ground_truth_rsl(excel_path: str = EXCEL_PATH) -> pd.DataFrame:
    """One row per photo on disk, with targets from add_targets."""
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Excel metadata not found at {excel_path}")
    df = pd.read_excel(excel_path)
    df['File Name'] = df['File Name'].astype(str).str.strip()
    df['Storage Group'] = df['Storage Group'].astype(str).str.strip()
    df = add_targets(df)
    df['image_path'] = df['File Name'].apply(lambda fn: os.path.relpath(image_path_for(fn), DATASET_ROOT))
    df = df[df['File Name'].apply(lambda fn: os.path.exists(image_path_for(fn)))].reset_index(drop=True)
    df['Stage_Label'] = df['Ripening Index Classification'].map(STAGE_NAMES)
    return df


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that have a shelf-life target (fruit with a known end-of-life day)."""
    return df.dropna(subset=['RSL']).reset_index(drop=True)


def get_train_test_split(df: pd.DataFrame, test_ratio: float = TEST_RATIO, random_state: int = RANDOM_SEED):
    """
    Fruit-level split: every photo of a fruit is in train or test, never both. Test fruit
    are drawn from the sorted list of all `Sample` IDs, so the split does not depend on
    row order or on which fruit have targets.
    """
    unique_samples = np.sort(df['Sample'].unique())
    rng = np.random.RandomState(random_state)
    test_samples = rng.choice(unique_samples, size=int(len(unique_samples) * test_ratio), replace=False)
    test_mask = df['Sample'].isin(test_samples)
    train_df = df[~test_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)
    print(f"Fruit-level split: {len(train_df)} train images ({train_df['Sample'].nunique()} fruit) | "
          f"{len(test_df)} test images ({test_df['Sample'].nunique()} fruit)")
    return train_df, test_df


def _map(fn, items):
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        return list(ex.map(fn, items))


def _prepared(file_name: str):
    img = load_image(image_path_for(file_name))
    return prepare_image(img)


def build_feature_refs(train_meta: pd.DataFrame) -> dict:
    """
    Colour references from training photos only:
    - bg_ref_bgr: median of per-image background medians over neutral backgrounds
    - ref_lab: mean of per-image mean CIELAB over Stage 1 photos, after normalisation
    delta_e_p99 is added by build_or_load_dataset from the extraction pass.
    """
    def bg_of(fn):
        img, mask, ok = _prepared(fn)
        if not ok:
            return None
        frac, bg, v = measure_background(img, mask)
        return bg if bg is not None and background_is_neutral(frac, v) else None

    bgs = [b for b in _map(bg_of, train_meta['File Name']) if b is not None]
    if not bgs:
        raise RuntimeError("No training photo has a neutral background; cannot build colour reference.")
    bg_ref = np.median(np.stack(bgs), axis=0)
    print(f"Background reference from {len(bgs)} training photos: BGR {np.round(bg_ref, 1).tolist()}")

    def lab_of(fn):
        img, mask, ok = _prepared(fn)
        if not ok:
            return None
        img, _ = normalise_colour(img, mask, bg_ref)
        return to_lab(img)[mask > 0].mean(axis=0)

    stage1 = train_meta[train_meta['Ripening Index Classification'] == 1]['File Name']
    labs = [x for x in _map(lab_of, stage1) if x is not None]
    ref_lab = np.mean(np.stack(labs), axis=0)
    print(f"Stage 1 CIELAB reference from {len(labs)} training photos: {np.round(ref_lab, 2).tolist()}")
    return {"bg_ref_bgr": [float(x) for x in bg_ref], "ref_lab": [float(x) for x in ref_lab]}


HIST_EDGES = np.arange(0.0, DELTA_E_HIST_MAX + DELTA_E_HIST_BIN, DELTA_E_HIST_BIN)


def _extract_single(task):
    """Returns (idx, features or None, mask_fraction, ΔE histogram or None, warning list)."""
    idx, file_name, refs, want_hist = task
    try:
        img, mask, ok = _prepared(file_name)
        frac = float(np.mean(mask > 0))
        if not ok:
            log.warning("Fruit not found in %s (mask fraction %.3f)", file_name, frac)
            return idx, None, frac, None, []
        img, warnings = normalise_colour(img, mask, refs["bg_ref_bgr"])
        feats = compute_features(img, mask, refs["ref_lab"])
        hist = None
        if want_hist:
            de = pixel_delta_e(to_lab(img)[mask > 0], refs["ref_lab"])
            hist = np.histogram(np.clip(de, 0, DELTA_E_HIST_MAX - 1e-6), bins=HIST_EDGES)[0]
        return idx, feats, frac, hist, warnings
    except Exception:
        log.exception("Feature extraction failed for %s", file_name)
        return idx, None, float("nan"), None, []


def histogram_percentile(hist: np.ndarray, pct: float) -> float:
    """Upper edge of the bin where the cumulative share first reaches pct %."""
    cum = np.cumsum(hist) / max(hist.sum(), 1)
    return float(HIST_EDGES[1:][np.searchsorted(cum, pct / 100.0)])


def build_or_load_dataset(force_recompute: bool = False) -> pd.DataFrame:
    """Load the cached feature table, or build it (references + extraction) and cache it."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not force_recompute and os.path.exists(CACHE_FILE):
        df = add_targets(pd.read_parquet(CACHE_FILE))
        print(f"Loaded {len(df)} records with {len(FEATURE_NAMES)} features from {CACHE_FILE}.")
        return df

    t0 = time.time()
    meta = compute_ground_truth_rsl()
    train_meta, _ = get_train_test_split(meta)
    refs = build_feature_refs(train_meta)

    train_files = set(train_meta['File Name'])
    tasks = [(i, fn, refs, fn in train_files) for i, fn in meta['File Name'].items()]
    print(f"Extracting features for {len(tasks)} photos with {N_WORKERS} threads...")
    results = _map(_extract_single, tasks)

    hist = np.zeros(len(HIST_EDGES) - 1, np.int64)
    rows, fracs, warned, failed = {}, {}, 0, []
    for idx, feats, frac, h, warnings in results:
        fracs[idx] = frac
        if feats is None:
            failed.append(meta.at[idx, 'File Name'])
            continue
        rows[idx] = feats
        warned += bool(warnings)
        if h is not None:
            hist += h

    refs["delta_e_p99"] = histogram_percentile(hist, COLOUR_MAP_PCT)
    print(f"Per-pixel ΔE {COLOUR_MAP_PCT:.0f}th percentile (training): {refs['delta_e_p99']:.1f}")

    fail_frac = len(failed) / len(meta)
    print(f"Failed images: {len(failed)} of {len(meta)} ({fail_frac * 100:.2f}%); "
          f"background-not-neutral warnings: {warned}")
    if fail_frac > MAX_EXTRACTION_FAIL_FRAC:
        sys.exit(f"Too many failed images ({fail_frac * 100:.2f}% > {MAX_EXTRACTION_FAIL_FRAC * 100:.0f}%).")

    keep = sorted(rows)
    out = meta.loc[keep].reset_index(drop=True)
    out['mask_fraction'] = [fracs[i] for i in keep]
    out = pd.concat([out, pd.DataFrame([rows[i] for i in keep])], axis=1)
    out.to_parquet(CACHE_FILE, index=False)
    with open(REFS_FILE, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=2)
    all_fracs = pd.Series(fracs)
    all_fracs.to_frame("mask_fraction").assign(**{"File Name": meta['File Name']}).to_csv(
        os.path.join(CACHE_DIR, "mask_fractions.csv"), index=False)
    print(f"Saved {len(out)} records to {CACHE_FILE} and references to {REFS_FILE} "
          f"in {time.time() - t0:.0f}s.")
    return out


def load_feature_refs() -> dict:
    with open(REFS_FILE, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    df = build_or_load_dataset(force_recompute=True)
    print("Mean dark_skin_pct by stage:")
    print(df.groupby('Ripening Index Classification')['dark_skin_pct'].mean().round(1).to_string())


def sample_library(df: pd.DataFrame, per_stage: int = None) -> pd.DataFrame:
    """Demo photos: `per_stage` held-out (test) photos per stage that the model classifies correctly.

    The list is written by scripts/build_sample_library.py and read from SAMPLE_LIBRARY_PATH.
    """
    from config import SAMPLE_LIBRARY_PATH, SAMPLES_PER_STAGE

    per_stage = per_stage or SAMPLES_PER_STAGE
    names = pd.read_csv(SAMPLE_LIBRARY_PATH)["File Name"]
    lib = df[df["File Name"].isin(set(names))]
    return (lib.sort_values(["Ripening Index Classification", "File Name"])
               .groupby("Ripening Index Classification").head(per_stage).reset_index(drop=True))


def candidate_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Held-out photos in a reproducible random order, for building the sample library."""
    _, test_df = get_train_test_split(df)
    return test_df.sort_values("File Name").sample(frac=1, random_state=RANDOM_SEED)
