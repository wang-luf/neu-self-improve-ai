"""Summarise the one-step WSP trainer run (strict reward, plus a lenient diagnostic re-score).

The training reward is strict: only a <weights> ... </weights> block is read. Many base-model answers put the program
in a ```weights code fence and add '#' comments instead, so this report also re-scores the saved programs with those
two forms accepted. The lenient score is a diagnostic only; it was not used for training.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

import numpy as np

from wsp_env import load_tasks, score_many

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/wsp_ppo"


def lenient(text: str) -> str:
    text = re.sub(r"```\s*weights?\b", "<weights>", text)
    if "<weights>" in text and "</weights>" not in text:
        head, _, tail = text.rpartition("<weights>")
        tail = tail.replace("```", "</weights>", 1)
        text = head + "<weights>" + tail
    return re.sub(r"#[^\n]*", "", text)


def summarise(rows: list[dict], scores: list[dict]) -> dict:
    out = {"n": len(rows), "strict_format_ok": float(np.mean([r["has_block"] for r in rows])),
           "strict_mean_reward": float(np.mean([r["reward"] for r in rows])),
           "lenient_format_ok": float(np.mean([s["has_block"] for s in scores])),
           "lenient_mean_reward": float(np.mean([s["reward"] for s in scores]))}
    fam = defaultdict(list)
    for r, s in zip(rows, scores):
        fam[r["family"]].append((r["reward"], s["reward"], s["normalized"]))
    out["by_family"] = {k: {"n": len(v), "strict": round(float(np.mean([a for a, _, _ in v])), 3),
                            "lenient": round(float(np.mean([b for _, b, _ in v])), 3)} for k, v in sorted(fam.items())}
    return out


def main():
    tasks = {t["id"]: t for t in load_tasks("data/wsp_eval.jsonl") + load_tasks("data/wsp_train.jsonl")}
    report = {}
    for tag in ("eval_step0", "eval_step1", "rollouts_step1"):
        rows = [json.loads(line) for line in open(f"{RUN}/{tag}.jsonl")]
        episodes = 100 if tag.startswith("eval") else 16
        scores = score_many([tasks[r["task"]] for r in rows], [lenient(r["program"]) for r in rows], episodes,
                            [0] * len(rows))
        report[tag] = summarise(rows, scores)
        if tag.startswith("eval"):
            report[tag]["named"] = {r["name"]: {"strict_return": r["mean_return"], "lenient_return": s["mean_return"],
                                                "lenient_valid_lines": s["valid_lines"], "lenient_invalid_lines": s["invalid_lines"]}
                                    for r, s in zip(rows, scores) if r["name"]}
    print(json.dumps(report, indent=1))
    open(f"{RUN}/report.json", "w").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
