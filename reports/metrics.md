# KalFresh metrics

All numbers below were produced by `python evaluate.py` (bundle trained 2026-12-10T19:45:36+00:00, Q10 = 2.080). Photo-level results go through `predict()`; photos it refuses are counted and left out of the error metrics.

Colour references (background colour, Stage 1 CIELAB mean, ΔE scale) come from the main training split and are reused in every fold; the models are retrained per fold.

## Grouped 5-fold cross-validation (by fruit)

| Metric | Mean ± std |
| :--- | :--- |
| Exact stage accuracy | 65.6 ± 2.1 % |
| Stage MAE | 0.358 ± 0.024 |
| Quadratic weighted kappa | 0.904 ± 0.009 |
| Days-left MAE (days) | 0.95 ± 0.03 |
| Days-left RMSE (days) | 1.43 ± 0.06 |

Photos refused by `predict()` across folds: 287 of 14140.

## Leave one storage group out

| Held-out group | Days-left MAE (days) | Stage accuracy |
| :--- | :--- | :--- |
| T10 (10 °C) | 3.09 | 54.2 % |
| T20 (20 °C) | 0.71 | 63.4 % |
| Tam (23 °C) | 0.53 | 61.9 % |

## Baselines (same folds, same target)

| Method | Days-left MAE, all photos | Days-left MAE, Stage 1–2 photos |
| :--- | :--- | :--- |
| KalFresh | 0.95 | 1.44 |
| date_only | 0.90 | 1.51 |
| hue_only | 1.10 | 1.68 |

Date-only uses the day of the experiment and the storage temperature (no photo). Hue-only uses the circular mean hue and the storage temperature. 13853 photos.

**KalFresh does not beat the date-only baseline on days-left MAE.**

## Per photo vs per fruit-day (sides a and b averaged)

| Unit | Stage accuracy | Days-left MAE | n |
| :--- | :--- | :--- | :--- |
| Photo | 65.6 % | 0.95 | 13853 |
| Fruit-day | 64.0 % | 0.91 | 7042 |

## Stage 1–2 photos (fruit that still look unripe)

- Days-left MAE: 1.44 days (5195 photos)
- Fruit whose end-of-life day is predicted within ±2 days: 85.0 % of 426 fruit

## FEFO vs FIFO simulation (held-out fruit)

60 simulated days, 10 arrivals and 8 sales per day, 20 seeds, pool of 83 held-out fruit that reach end of life. A fruit still unsold on its end-of-life day is waste.

| Policy | Waste % (mean ± std) |
| :--- | :--- |
| FIFO | 10.5 ± 0.5 |
| FEFO (KalFresh days left) | 6.3 ± 0.7 |

Relative waste reduction: 39.9 %.

## Perceptibility of the Stage 1 → 2 change

ΔE (CIELAB) between each fruit's last Stage 1 day and first Stage 2 day (426 fruit): median 3.78, IQR 2.54–5.41; 20.4 % below the just-noticeable difference ΔE 2.3.

## Colour robustness (held-out photos)

| Condition | Stage acc. (norm.) | Days MAE (norm.) | Stage acc. (no norm.) | Days MAE (no norm.) | Refused (norm. / no norm.) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| none_1 | 66.5 % | 0.95 | 65.5 % | 0.93 | 53 / 87 |
| brightness_0.8 | 66.8 % | 0.95 | 62.5 % | 1.55 | 48 / 979 |
| brightness_1.2 | 59.6 % | 1.08 | 54.8 % | 1.20 | 151 / 309 |
| colour_temperature_0.9 | 66.3 % | 0.98 | 38.9 % | 1.91 | 49 / 333 |
| colour_temperature_1.1 | 66.2 % | 0.93 | 40.8 % | 1.71 | 53 / 569 |

Brightness factors scale all channels; colour-temperature factors scale blue by the factor and red by its mirror (e.g. 1.1 → blue × 1.1, red × 0.9).
