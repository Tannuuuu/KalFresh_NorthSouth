"""Write models/model_bundle.sha256 for the current bundle. Run after every `python train.py`."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_PATH  # noqa: E402
from predict import bundle_hash_path, file_sha256  # noqa: E402

if __name__ == "__main__":
    digest = file_sha256(MODEL_PATH)
    with open(bundle_hash_path(MODEL_PATH), "w", encoding="utf-8") as f:
        f.write(f"{digest}  {os.path.basename(MODEL_PATH)}\n")
    print(f"SHA-256 {digest} written to {bundle_hash_path(MODEL_PATH)}")
