"""Copy reports/metrics.md into README.md between the METRICS markers (run after evaluate.py)."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
METRICS = os.path.join(ROOT, "reports", "metrics.md")
START = "<!-- METRICS:START -->"
END = "<!-- METRICS:END -->"


def metrics_block() -> str:
    """The metrics report with its title dropped and headings moved down one level."""
    with open(METRICS, encoding="utf-8") as f:
        lines = f.read().strip("\n").splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    body = "\n".join("#" + ln if ln.startswith("## ") else ln for ln in lines).strip("\n")
    return "\n" + body + "\n"


def sync() -> None:
    with open(README, encoding="utf-8") as f:
        text = f.read()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    with open(README, "w", encoding="utf-8") as f:
        f.write(head + START + metrics_block() + END + tail)


if __name__ == "__main__":
    sync()
    print("README metrics section updated from reports/metrics.md")
