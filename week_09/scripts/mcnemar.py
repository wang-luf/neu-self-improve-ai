"""Paired comparison (exact McNemar) of the AgentFlow planners under both scorers.

Usage: python mcnemar.py RESULTS_DIR
"""

import json
import sys
from math import comb
from pathlib import Path

root = Path(sys.argv[1])


def correct_sets(label):
    judge_wrong = {int(i) for i in json.loads((root / label / "final_scores_direct_output.json").read_text())["wrong_pids"]}
    verifier = set(json.loads((root / label / "general_verifier_scores.json").read_text())["correct_pids"])
    return {"judge": set(range(1000)) - judge_wrong, "verifier": verifier}


def p_value(b, c):  # exact two-sided McNemar
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


runs = {name: correct_sets(name) for name in
        ["Qwen-direct", "AgentFlow-base", "AgentFlow-part1-step25", "AgentFlow-part2-step25"]}
pairs = [("AgentFlow-base", "Qwen-direct"), ("AgentFlow-part1-step25", "AgentFlow-base"),
         ("AgentFlow-part2-step25", "AgentFlow-base"), ("AgentFlow-part2-step25", "AgentFlow-part1-step25")]
for scorer in ("judge", "verifier"):
    for a, b in pairs:
        gained, lost = len(runs[a][scorer] - runs[b][scorer]), len(runs[b][scorer] - runs[a][scorer])
        print(f"{scorer:8s} {a} vs {b}: +{gained} / -{lost} (net {gained - lost:+d}), McNemar p={p_value(gained, lost):.3f}")
