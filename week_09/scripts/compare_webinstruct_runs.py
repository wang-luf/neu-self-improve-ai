"""Per-category judge accuracy of several runs on the WebInstruct-verified test split.

Usage: python compare_webinstruct_runs.py DATA_JSON RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds output_<i>.json files and final_scores_direct_output.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    runs = {Path(d).name: d for d in sys.argv[2:]}
    correct = {}
    for name, run_dir in runs.items():
        scores = json.loads((Path(run_dir) / "final_scores_direct_output.json").read_text())
        wrong = {int(i) for i in scores["wrong_pids"]}
        correct[name] = {i for i in range(len(data)) if i not in wrong}

    by_cat = Counter(row["category"] for row in data)
    cats = [c for c, n in by_cat.most_common() if n >= 20]
    header = f"{'category':<14}{'n':>5}" + "".join(f"{name[:22]:>24}" for name in runs)
    print(header)
    for cat in cats + ["ALL"]:
        ids = [i for i, row in enumerate(data) if cat == "ALL" or row["category"] == cat]
        cells = "".join(f"{len(correct[name] & set(ids)) / len(ids):>24.3f}" for name in runs)
        print(f"{cat:<14}{len(ids):>5}{cells}")

    names = list(runs)
    for a, b in zip(names, names[1:]):
        gained, lost = len(correct[b] - correct[a]), len(correct[a] - correct[b])
        print(f"{b} vs {a}: gained {gained}, lost {lost}, net {gained - lost:+d}")


if __name__ == "__main__":
    main()
