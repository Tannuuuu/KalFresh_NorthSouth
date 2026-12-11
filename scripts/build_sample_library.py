"""Pick the app's demo photos: SAMPLES_PER_STAGE held-out photos per stage whose predicted stage
equals the dataset label. Writes data/sample_library.csv. Run after every retrain."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SAMPLE_LIBRARY_PATH, SAMPLES_PER_STAGE  # noqa: E402
from dataset import build_or_load_dataset, candidate_samples, image_path_for  # noqa: E402
from predict import load_bundle, predict  # noqa: E402


def main() -> None:
    bundle = load_bundle()
    picks = []
    for stage, group in candidate_samples(build_or_load_dataset()).groupby("Ripening Index Classification"):
        found, tried = 0, 0
        for name in group["File Name"]:
            tried += 1
            res = predict(image_path_for(name), temperature_c=20.0, bundle=bundle)
            if res.get("ripening_stage") == stage:
                picks.append({"File Name": name, "Ripening Index Classification": stage})
                found += 1
                if found == SAMPLES_PER_STAGE:
                    break
        print(f"Stage {stage}: {found} picked after {tried} tried")
    pd.DataFrame(picks).to_csv(SAMPLE_LIBRARY_PATH, index=False)
    print(f"wrote {SAMPLE_LIBRARY_PATH}")


if __name__ == "__main__":
    main()
