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
CHILLING_WARNING_C = 5.0

# Sell-by windows (business rule). Checked in order; first match wins.
# Long: days > 7 · Medium: 3 <= days <= 7 · Short: 1 <= days < 3 · Expired: days < 1
SELL_WINDOWS = [
    {"window": "Long", "min_days": 7.0, "inclusive": False, "action": "Normal stock"},
    {"window": "Medium", "min_days": 3.0, "inclusive": True, "action": "Sell before newer stock (FEFO priority)"},
    {"window": "Short", "min_days": 1.0, "inclusive": True, "action": "Sell now or use in prepared food"},
    {"window": "Expired", "min_days": float("-inf"), "inclusive": True, "action": "Remove from sale"},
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

# Colour perception
JND_DELTA_E = 2.3

# Uploads
MAX_UPLOAD_MEGAPIXELS = 25
