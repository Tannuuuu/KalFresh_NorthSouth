"""Record current behaviour to reports/baseline_before.json (spec Phase 0.2).

Captures: evaluate.py output, predict() vs raw-model accuracy on the held-out split,
and predict() output for each give_as_inputs_to_test image at several temperatures.
Run from the repo root: python scripts/record_baseline.py
"""

import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import REPO_DIR, REPORTS_DIR  # noqa: E402
from evaluate import evaluate_system, print_pipeline_summary  # noqa: E402
from predict import predict  # noqa: E402

BASELINE_TEMPS_C = [10.0, 15.0, 16.0, 23.0, 28.0]


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        evaluate_system()
        summary = print_pipeline_summary()

    test_dir = os.path.join(REPO_DIR, "give_as_inputs_to_test")
    samples = {}
    for name in sorted(os.listdir(test_dir)):
        path = os.path.join(test_dir, name)
        samples[name] = {str(t): predict(path, temperature_c=t) for t in BASELINE_TEMPS_C}
        for res in samples[name].values():
            res["image_path"] = f"give_as_inputs_to_test/{name}"

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = {
        "evaluate_py_output": buf.getvalue().splitlines(),
        "pipeline_vs_raw": summary,
        "give_as_inputs_to_test": samples,
    }
    with open(os.path.join(REPORTS_DIR, "baseline_before.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(buf.getvalue())


if __name__ == "__main__":
    main()
