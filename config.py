"""Project-wide constants. Every tunable number lives here."""

import os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(REPO_DIR, "Hass Avocado Ripening Photographic Dataset")
MODEL_PATH = os.path.join(REPO_DIR, "models", "model_bundle.joblib")
REPORTS_DIR = os.path.join(REPO_DIR, "reports")

# Ripening stages (dataset authors' names). Stage 4 ends shelf life.
STAGE_NAMES = {
    1: "Underripe",
    2: "Breaking",
    3: "Ripe (first stage)",
    4: "Ripe (second stage)",
    5: "Overripe",
}
END_OF_LIFE_STAGE = 4

# Temperatures (°C)
AMBIENT_ASSUMED_C = 23.0
GROUP_TEMP_C = {"T10": 10.0, "T20": 20.0, "Tam": AMBIENT_ASSUMED_C}
T_REF_C = 20.0
RECOMMENDED_STORAGE_C = 10.0
DEFAULT_TEMPERATURE_C = 20.0
TEMP_MIN_C = 0.0
TEMP_MAX_C = 50.0
VALIDATED_MIN_C = 10.0
VALIDATED_MAX_C = AMBIENT_ASSUMED_C
HEAT_WARNING_C = 40.0
CHILLING_WARNING_C = 10.0

# Ripeness groups shown to the user: neighbouring stages that look alike are merged.
# Unripe = Stage 1, Ripening = Stages 2-3, Ready/past = Stages 4-5.
GROUP_NAMES = {1: "Unripe", 2: "Ripening", 3: "Ready/past"}
STAGE_TO_GROUP = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3}

# Sell-by windows (business rule): one window and one action per ripeness group.
SELL_WINDOWS = [
    {"group": 1, "window": "Unripe", "action": "Normal stock, let it ripen"},
    {"group": 2, "window": "Ripening", "action": "Sell before newer stock (FEFO priority)"},
    {"group": 3, "window": "Ready/past", "action": "Sell today or use in prepared food; remove if overripe"},
]
EARLY_WARNING_DAYS = 3.0

# Data / model
IMAGE_SIZE = 192
TEST_RATIO = 0.2
RANDOM_SEED = 42
N_FOLDS = 5

# Segmentation and out-of-range checks
MASK_MIN_FRAC = 0.05
MASK_MAX_FRAC = 0.90
OOD_PCT_LOW = 0.5
OOD_PCT_HIGH = 99.5
OOD_MAX_FEATURES_OUT = 5

# Unusual photos (more than OOD_MAX_FEATURES_OUT features out of range) fall back to a model on
# colour features only, which are less affected by sharpness, highlights and shadows.
COLOUR_FEATURES = (
    "mean_r", "mean_g", "mean_b", "norm_r", "norm_g", "norm_b", "exg", "exr", "ndci", "rg_ratio",
    "h_mean", "s_mean", "l_mean", "a_mean", "b_mean", "chroma", "delta_e", "browning_ratio",
    "color_decay_index", "dark_skin_pct", "p90_a",
)
# The colour-only model accepts colours up to this fraction of the training range beyond each end
# (e.g. a fruit greener or darker than any training fruit). Tree models treat values past the end
# like the end value, and skin colour changes one way with ripening.
COLOUR_RANGE_MARGIN = 0.5
# Pale flesh-coloured pixels (CIELAB). An unusual photo with more than FLESH_MAX_FRAC of them is
# not forecast: cut fruit and very pale skin cannot be told apart from colour.
FLESH_L_MIN = 65.0
FLESH_B_MIN = 30.0
FLESH_MAX_FRAC = 0.10

# Colour perception
JND_DELTA_E = 2.3

# Uploads
MAX_UPLOAD_MEGAPIXELS = 25

# Segmentation (features.segment_fruit / prepare_image)
SEG_BLUR_KSIZE = 5             # Gaussian blur before Otsu
SEG_MORPH_KSIZE = 5            # open/close kernel
SEG_CORNER_PX = 10             # corner patch size used to detect a bright background
SEG_BRIGHT_BG = 130.0          # mean corner grey above this = bright background
SEG_MIN_CONTOUR_FRAC = 0.02    # largest contour must cover this share to be used
SEGMENT_LONG_SIDE = 384        # first-pass segmentation size (longest side, px)
CROP_PAD_FRAC = 0.10           # padding around the fruit bounding box

# Texture (features)
ERODE_KSIZE = 7                # ellipse kernel used to keep texture inside the fruit
GLCM_LEVELS = 16               # grey levels for the co-occurrence matrix

# Dark-skin pixel rule: L* < DARK_L_MAX or (a* > DARK_A_MIN and ExR > DARK_EXR_MIN)
DARK_L_MAX = 35.0
DARK_A_MIN = -5.0
DARK_EXR_MIN = 0.13

# Colour normalisation against a neutral background (white reference)
BG_MIN_FRAC = 0.20             # background must cover at least this share of the image
BG_MIN_V = 150.0               # and have median HSV value at least this

# Colour-change map
DELTA_E_HIST_BIN = 0.1         # histogram bin width for the per-pixel ΔE percentile
DELTA_E_HIST_MAX = 200.0       # histogram upper edge
COLOUR_MAP_PCT = 99.0          # percentile of training per-pixel ΔE mapped to full scale
COLOUR_MAP_ALPHA = 0.55        # overlay opacity on fruit pixels

# Feature extraction run
MAX_EXTRACTION_FAIL_FRAC = 0.01  # fail the dataset build above this share of failed images

# Models (LightGBM). Hyperparameters unchanged from the original train.py.
LGBM_STAGE_PARAMS = dict(learning_rate=0.06, num_leaves=35, max_depth=8, subsample=0.85,
                         colsample_bytree=0.85, random_state=RANDOM_SEED, verbosity=-1)
LGBM_RSL_PARAMS = dict(learning_rate=0.05, num_leaves=35, max_depth=8, subsample=0.85,
                       colsample_bytree=0.85, random_state=RANDOM_SEED, verbosity=-1)
LGBM_MAX_ESTIMATORS = 2000     # upper bound; early stopping picks the number used
EARLY_STOPPING_ROUNDS = 50

# Q10 sensitivity: ambient (Tam) temperatures tried in reports/q10_sensitivity.json
Q10_SENSITIVITY_AMBIENT_C = [21.0, 22.0, 23.0, 24.0, 25.0]

# Messages returned by predict() (shown verbatim in the app and CLI)
ERR_NO_FRUIT = "Fruit not found in image"
ERR_TEMP_RANGE = "Temperature must be between 0 and 50 °C."
ERR_PALE = ("Please upload a photo of a whole, uncut avocado. This photo shows pale, "
            "flesh-coloured areas that KalFresh cannot read reliably.")
COLOUR_ONLY_NOTE = "Estimated from skin colour only, as this photo differs from the training photos."
ERR_OOD = "This image is unlike the training photos (lighting, background or framing). No forecast given."
WARN_HEAT = "Above 40 °C: risk of heat damage. Move to cool storage."
WARN_CHILL = "Below 10 °C: risk of chilling injury."
RECOMMEND_ALREADY_COLD = "Already at or below the recommended 10 °C."
RECOMMEND_MOVE = ("Moving the fruit from {temp:.1f} °C to the recommended {rec:.1f} °C is estimated to add "
                  "{gain:.1f} days of shelf life.")

# Sample library in the app: photos per stage, drawn from held-out fruit
SAMPLES_PER_STAGE = 2
SAMPLE_LIBRARY_PATH = os.path.join(REPO_DIR, "data", "sample_library.csv")

# FEFO vs FIFO simulation (evaluate.simulate_policy)
SIM_ARRIVALS_PER_DAY = 10
SIM_DEMAND_PER_DAY = 8
SIM_SEEDS = 20
SIM_DAYS = 60

# Evaluation details
EOL_TOLERANCE_DAYS = 2.0          # "predicted end-of-life day within ±2 days"
EARLY_STAGES = (1, 2)             # stages that still look unripe
ROBUST_BRIGHTNESS = (0.8, 1.2)    # brightness factors (±20 %)
ROBUST_COLOUR_TEMP = (0.9, 1.1)   # factor applied to B (and its inverse partner to R): ±10 %

# Security
ERR_IMAGE_TOO_LARGE = "Image too large. Please upload a photo under 25 megapixels."
ERR_UPLOAD_UNREADABLE = "Could not read this file. Please upload a JPG or PNG photograph."
IN_MEMORY_NOTE = "Uploaded images are analysed in memory and not saved."
