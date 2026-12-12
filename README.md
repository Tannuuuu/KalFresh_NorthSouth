<div align="center">

# 🥑 KalFresh

**One photo of an avocado → its ripeness, the days of shelf life it has left, and what to do with it today.**

<a href="https://kalfresh-northsouthgit.streamlit.app/"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live app" height="34"></a>

### 🚀 Live app: [kalfresh-northsouthgit.streamlit.app](https://kalfresh-northsouthgit.streamlit.app/)

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://kalfresh-northsouthgit.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E7D32)](https://lightgbm.readthedocs.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Dataset](https://img.shields.io/badge/Dataset-14%2C710%20photos%20%C2%B7%20478%20Hass%20avocados-success)](https://doi.org/10.17632/3xd9n945v8)
[![Ripeness group](https://img.shields.io/badge/Ripeness%20group%20accuracy-84.4%25-brightgreen)](#-results)
[![Days left](https://img.shields.io/badge/Days--left%20error-0.95%20days-blue)](#-results)
[![Validation](https://img.shields.io/badge/Validation-5--fold%20CV%20grouped%20by%20fruit-informational)](#-results)

**IIT Bombay AI Hackathon · Team North-South**

</div>

---

KalFresh takes one photo of a Hass avocado and a storage temperature. It estimates:

- the **ripeness group**: Unripe (Stage 1), Ripening (Stages 2–3) or Ready/past (Stages 4–5), from a model trained on the dataset's 5-stage scale,
- the **days left** until the end of shelf life at that temperature,
- the **sell-by window** and what to do with the fruit (FEFO: first expired, first out),
- how many days moving the fruit to **10 °C** would add.

It was built for the IIT Bombay Computer Vision AI Hackathon. It is a decision aid trained on one public photo dataset, not a replacement for checking the fruit.

## 🚫 What it does not do

- It does not measure firmness, dry matter, internal defects or anything inside the fruit. It only sees the skin colour and texture in the photo.
- It does not use any sensor input other than the temperature you enter.
- It does not return a certainty score.
- It was trained on Hass avocados photographed on a plain background at 10, 20 and about 23 °C. Other varieties, other fruit, busy backgrounds or other lighting may give wrong answers. Photos that look unlike the training photos are answered from skin colour only, and cut or very pale fruit is refused (see *Input checks*).
- Below 10 °C or above 40 °C the result carries a short warning.

## 📦 Dataset

Xavier et al., *Hass Avocado Ripening Photographic Dataset*, Mendeley Data, DOI [10.17632/3xd9n945v8](https://doi.org/10.17632/3xd9n945v8).

The repository contains a copy in `Hass Avocado Ripening Photographic Dataset/`: 14,710 photos of 478 fruit, two sides (a and b) per fruit per day. The fruit were kept in three storage groups: T10 (10 °C), T20 (20 °C) and Tam (room temperature, assumed to be 23 °C here). Each photo has an expert ripening stage:

| Stage | Name |
| :--- | :--- |
| 1 | Underripe |
| 2 | Breaking |
| 3 | Ripe (first stage) |
| 4 | Ripe (second stage) |
| 5 | Overripe |

The dataset is third-party. Check its licence before redistributing the photos.

## ⚙️ How it works

1. **Finding the fruit.** The fruit is separated from the background, cropped with padding, padded to a square and resized to 192 × 192 pixels. If no fruit is found, or the fruit fills more than 90 % of the frame, the result is `"Fruit not found in image"`.
2. **Colour normalisation.** If the background is neutral and bright enough, each colour channel is scaled so the background matches the average training background. If it is not, a warning says colour-based results may be less reliable.
3. **Features.** 38 numbers are computed from the fruit pixels only (`features.FEATURE_NAMES`):
   - colour statistics in RGB, HSV (with circular hue) and CIELAB,
   - colour indices (excess green, excess red, green–red difference),
   - the share of dark, non-green skin (`dark_skin_pct`; normal Hass darkening, not decay),
   - spread statistics,
   - texture (GLCM statistics and the variance of the Laplacian) inside an eroded mask, so the background edge is not counted.
4. **Stage model.** An ordinal LightGBM model: four binary classifiers for "stage > k".
5. **Days-left model.** A LightGBM regressor predicts days left at the reference temperature of 20 °C. Days left at temperature T is:

   `days_left(T) = max(0, prediction_at_20 / Q10 ** ((T − 20) / 10))`

6. **Validation.** Both models use early stopping chosen by 5-fold cross-validation grouped by fruit. All photos of one fruit are either in training or in testing, never both: 383 training fruit and 95 test fruit.

### End of life and censored fruit

A fruit's **end-of-life day** is the first day its stage is 4 or higher. Days left on any photo = end-of-life day − photo day, and never less than 0.

426 fruit reach Stage 4 during the experiment. 52 never do (T10: 26, T20: 13, Tam: 13). Their end of life is unknown, so they are left out of training and of the error metrics (`reports/censored.json`).

### Q10

Q10 is fitted from the training fruit, not taken from the literature:

1. Average each storage group's total life (its end-of-life day).
2. Fit a straight line through log(average life) against temperature.
3. Q10 = exp(−10 × slope).

From 343 training fruit, **Q10 = 2.080**. Because the Tam temperature is assumed, `reports/q10_sensitivity.json` shows how Q10 changes with that assumption:

| Assumed room temperature | 21 °C | 22 °C | 23 °C | 24 °C | 25 °C |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Q10 | 2.306 | 2.191 | 2.080 | 1.978 | 1.885 |

## 📤 Output

### Sell-by windows

The model predicts the dataset's 5 stages; the app shows them as 3 ripeness groups, because neighbouring stages look alike in photos (most stage errors are one stage off). The window and action follow the group. Days left is shown alongside and is what the FEFO simulation sorts by.

| Stages | Group / window | Action |
| :--- | :--- | :--- |
| 1 | Unripe | Normal stock, let it ripen |
| 2–3 | Ripening | Sell before newer stock (FEFO priority) |
| 4–5 | Ready/past | Sell today or use in prepared food; remove if overripe |

**Early warning.** If the fruit still looks unripe (Stage 1 or 2) but has 3 days or fewer left, the result flags it: "Looks unripe, but forecast to reach end of shelf life within N days."

### Temperature range and warnings

Temperatures from 0 to 50 °C are accepted; anything else is an error. The result carries a `warnings` list:

- **Above 40 °C:** "Above 40 °C: risk of heat damage. Move to cool storage."
- **Below 10 °C:** "Below 10 °C: risk of chilling injury."

No other temperature warnings are shown.

### Input checks

- No fruit found → `{"error": "Fruit not found in image"}`.
- **Unusual photos.** If more than 5 of the 38 features fall outside the 0.5–99.5 percentile range of the training photos (sharp close-ups, strong highlights, other backgrounds), the forecast comes from a second model trained on the 21 colour features only, and the result sets `"colour_only": true`. On the 2,654 labelled held-out photos this colour-only model gets 63.9 % of stages exact and 98.4 % within one stage; it answers 51 of them through `predict()`, 74.5 % exact. All five photos in `give_as_inputs_to_test/` now get a forecast.
- **Cut or very pale fruit.** An unusual photo where more than 10 % of the fruit pixels are pale and yellow like avocado flesh (L* > 65, b* > 30) → `{"error": "Please upload a photo of a whole, uncut avocado. This photo shows pale, flesh-coloured areas that KalFresh cannot read reliably."}`. The model reads skin, and was never shown cut fruit; very pale skin and cut flesh cannot be told apart by colour. 2 of the 2,654 held-out photos are refused this way.
- **Not like an avocado.** If the colour features are also far outside the training range (more than 5 of 21 beyond half the range again on either side) → `{"error": "This image is unlike the training photos (lighting, background or framing). No forecast given."}`. A red or blue object is refused this way.
- The app's sample photos are held-out photos the model classifies correctly, picked by `scripts/build_sample_library.py` (rerun it after retraining). They demonstrate the app; accuracy figures are in the results above.
- In the app, uploads over 10 MB or 25 megapixels are refused. Uploaded images are analysed in memory and not saved.
- The model file is checked against `models/model_bundle.sha256` before loading. If the hash does not match, the model is not loaded.

## 📊 Results

All numbers below are copied from `reports/metrics.md` by `scripts/sync_readme_metrics.py`. Do not edit them by hand.

<!-- METRICS:START -->
All numbers below were produced by `python evaluate.py` (bundle trained 2026-12-11T13:43:48+00:00, Q10 = 2.080). Photo-level results go through `predict()`; photos it refuses are counted and left out of the error metrics.

Colour references (background colour, Stage 1 CIELAB mean, ΔE scale) come from the main training split and are reused in every fold; the models are retrained per fold.

### Grouped 5-fold cross-validation (by fruit)

| Metric | Mean ± std |
| :--- | :--- |
| Ripeness-group accuracy (Unripe 1 · Ripening 2–3 · Ready/past 4–5) | 84.4 ± 1.2 % |
| Exact stage accuracy (5 stages) | 65.6 ± 2.1 % |
| Within one stage | 98.6 ± 0.6 % |
| Stage MAE | 0.358 ± 0.025 |
| Quadratic weighted kappa | 0.904 ± 0.009 |
| Days-left MAE (days) | 0.95 ± 0.03 |
| Days-left RMSE (days) | 1.43 ± 0.05 |

Photos refused by `predict()` across folds: 57 of 14140.

### Leave one storage group out

| Held-out group | Days-left MAE (days) | Stage accuracy |
| :--- | :--- | :--- |
| T10 (10 °C) | 3.13 | 54.3 % |
| T20 (20 °C) | 0.70 | 63.4 % |
| Tam (23 °C) | 0.53 | 62.1 % |

### Baselines (same folds, same target)

| Method | Days-left MAE, all photos | Days-left MAE, Stage 1–2 photos |
| :--- | :--- | :--- |
| KalFresh | 0.95 | 1.44 |
| date_only | 0.90 | 1.51 |
| hue_only | 1.10 | 1.69 |

Date-only uses the day of the experiment and the storage temperature (no photo). Hue-only uses the circular mean hue and the storage temperature. 14083 photos.

**KalFresh does not beat the date-only baseline on days-left MAE.**

### Per photo vs per fruit-day (sides a and b averaged)

| Unit | Stage accuracy | Days-left MAE | n |
| :--- | :--- | :--- | :--- |
| Photo | 65.6 % | 0.95 | 14083 |
| Fruit-day | 64.0 % | 0.91 | 7059 |

### Stage 1–2 photos (fruit that still look unripe)

- Days-left MAE: 1.44 days (5269 photos)
- Fruit whose end-of-life day is predicted within ±2 days: 84.7 % of 426 fruit

### FEFO vs FIFO simulation (held-out fruit)

60 simulated days, 10 arrivals and 8 sales per day, 20 seeds, pool of 83 held-out fruit that reach end of life. A fruit still unsold on its end-of-life day is waste.

| Policy | Waste % (mean ± std) |
| :--- | :--- |
| FIFO | 10.5 ± 0.5 |
| FEFO (KalFresh days left) | 6.3 ± 0.7 |

Relative waste reduction: 39.9 %.

### Perceptibility of the Stage 1 → 2 change

ΔE (CIELAB) between each fruit's last Stage 1 day and first Stage 2 day (426 fruit): median 3.78, IQR 2.54–5.41; 20.4 % below the just-noticeable difference ΔE 2.3.

### Colour robustness (held-out photos)

| Condition | Stage acc. (norm.) | Days MAE (norm.) | Stage acc. (no norm.) | Days MAE (no norm.) | Refused (norm. / no norm.) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| none_1 | 66.6 % | 0.94 | 65.9 % | 0.93 | 2 / 11 |
| brightness_0.8 | 67.0 % | 0.94 | 61.6 % | 1.28 | 2 / 0 |
| brightness_1.2 | 60.7 % | 1.07 | 55.6 % | 1.20 | 35 / 220 |
| colour_temperature_0.9 | 66.4 % | 0.97 | 39.4 % | 1.85 | 3 / 48 |
| colour_temperature_1.1 | 66.5 % | 0.92 | 48.8 % | 1.68 | 2 / 5 |

Brightness factors scale all channels; colour-temperature factors scale blue by the factor and red by its mirror (e.g. 1.1 → blue × 1.1, red × 0.9).
<!-- METRICS:END -->

## 🚀 Usage

Requires Python 3.11 (tested with 3.11.16).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### App

```bash
streamlit run app.py
```

Then open http://localhost:8501, or use the live app at https://kalfresh-northsouthgit.streamlit.app/.

### Command line

```bash
python predict.py --image give_as_inputs_to_test/avo_2.jpeg --temp 23 --json
python predict.py --file T20_d01_001_a_1 --temp 20        # a dataset photo, exact File Name
python predict.py --sample 1 --group T20 --temp 20        # first photo of fruit 1 in group T20
```

At 10 °C or below the fruit is already cold-stored, so `recommended_storage_c` is the storage temperature itself, `days_at_recommended` equals `days_left`, and `days_gained` is 0.

Real output of the first command:

```json
{
  "image_path": "give_as_inputs_to_test/avo_2.jpeg",
  "ripening_stage": 2,
  "ripening_stage_name": "Breaking",
  "ripeness_group": 2,
  "ripeness_group_name": "Ripening",
  "days_left": 3.3,
  "temperature_c": 23.0,
  "sell_window": "Ripening",
  "action": "Sell before newer stock (FEFO priority)",
  "early_warning": false,
  "early_warning_text": "Looks unripe, but forecast to reach end of shelf life within 3.3 days.",
  "recommended_storage_c": 10.0,
  "days_at_recommended": 8.7,
  "days_gained": 5.4,
  "recommendation_text": "Moving the fruit from 23.0 °C to the recommended 10.0 °C is estimated to add 5.4 days of shelf life.",
  "warnings": [],
  "colour_only": false,
  "features": {
    "lightness_L": 41.303,
    "red_green_a": -8.084,
    "colour_distance_deltaE": 6.941,
    "excess_green_index": 0.141,
    "excess_red_index": 0.119,
    "dark_skin_pct": 25.508,
    "texture_energy": 0.359,
    "fine_texture_laplacian": 584.744
  }
}
```

### Rebuild everything

```bash
pip install -r requirements-dev.txt
python dataset.py                         # features -> data/avocado_features.parquet, data/feature_refs.json
python train.py                           # models -> models/model_bundle.joblib, reports/censored.json, reports/q10_sensitivity.json
python scripts/write_bundle_hash.py       # models/model_bundle.sha256
python evaluate.py                        # reports/metrics.json, reports/metrics.md
python scripts/sync_readme_metrics.py     # copies the metrics into this README
pytest -q
```

### Package versions

From `requirements.txt`:

- opencv-python-headless 5.1.0.95
- numpy 2.4.6
- pandas 3.1.2
- openpyxl 3.1.5
- pyarrow 26.0.1
- scikit-learn 1.9.1
- scikit-image 0.26.0
- lightgbm 4.7.0
- joblib 1.6.0
- streamlit 1.68.0
- pillow 13.0.0

Development tools (in `requirements-dev.txt`): pytest 9.2.0, pip-audit 2.9.0, ruff 0.14.0.

## 🗂️ Repository layout

| Path | What it is |
| :--- | :--- |
| `config.py` | All constants (temperatures, thresholds, sell windows, messages) |
| `features.py` | Fruit finding, colour normalisation, the 38 features, colour-change map |
| `dataset.py` | Targets, fruit-level split, feature table and colour references |
| `ordinal.py` | Ordinal stage model and grouped early stopping |
| `train.py` | Q10 fit and model training; saves the bundle |
| `predict.py` | `predict()` and the command line |
| `evaluate.py` | All reported metrics |
| `safety.py` | HTML escaping and the upload size check |
| `app.py` | Streamlit app |
| `scripts/` | Bundle hash, README metrics sync, baseline recorder |
| `reports/` | Metrics, per-phase check outputs, audit output |
| `tests/` | pytest suite |

## 👥 Team North-South

Built for the IIT Bombay AI Hackathon by:

| Member | GitHub |
| :--- | :--- |
| Tanisha | [@Tannuuuu](https://github.com/Tannuuuu) |
| Ramyasri | [@ramyasri848](https://github.com/ramyasri848) |

## 📄 Licence

The code is under the MIT licence (`LICENSE`). The dataset is third-party; see *Dataset*.
