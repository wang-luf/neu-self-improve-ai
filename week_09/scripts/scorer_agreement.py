"""Agreement between the local Qwen judge (official AgentFlow prompt) and TIGER-Lab/general-verifier.

Usage: python scorer_agreement.py RUN_DIR [RUN_DIR ...]
"""

import json
import sys
from pathlib import Path

for run_dir in map(Path, sys.argv[1:]):
    judge_wrong = {int(i) for i in json.loads((run_dir / "final_scores_direct_output.json").read_text())["wrong_pids"]}
    verifier_right = set(json.loads((run_dir / "general_verifier_scores.json").read_text())["correct_pids"])
    judge_right = set(range(1000)) - judge_wrong
    both = len(judge_right & verifier_right)
    print(f"{run_dir.name:<26} judge={len(judge_right):4d} verifier={len(verifier_right):4d} both={both:4d} "
          f"judge-only={len(judge_right - verifier_right):4d} verifier-only={len(verifier_right - judge_right):4d} "
          f"agreement={(1000 - len(judge_right ^ verifier_right)) / 10:.1f}%")
