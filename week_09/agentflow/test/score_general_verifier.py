"""Second scorer: TIGER-Lab/general-verifier, the answer verifier released with WebInstruct-verified.

The student answer is the last <answer>...</answer> block of the run's output
(or the last 300 characters when there is none). The verifier is served with
vLLM (`vllm serve TIGER-Lab/general-verifier --port 8020`) and prompted exactly
as on its model card; the decision is the last "Final Decision: Yes/No" in the
generated text (greedy, up to 1024 new tokens). Missing decisions count as No.

Usage: python score_general_verifier.py DATA_JSON RUN_DIR [--url http://localhost:8020/v1]
Writes RUN_DIR/general_verifier_scores.json.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

PROMPT = (
    "User: ### Question: {question}\n\n"
    "### Ground Truth Answer: {ground_truth}\n\n"
    "### Student Answer: {student_answer}\n\n"
    "For the above question, please verify if the student's answer is equivalent to the ground truth answer.\n"
    "Do not solve the question by yourself; just check if the student's answer is equivalent to the ground truth answer.\n"
    "If the student's answer is correct, output \"Final Decision: Yes\". If the student's answer is incorrect, "
    "output \"Final Decision: No\". Assistant:"
)


def student_answer(output):
    text = str(output.get("direct_output") or "")
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else text.strip()[-300:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_json")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--url", default="http://localhost:8020/v1")
    args = parser.parse_args()

    data = json.loads(Path(args.data_json).read_text())
    client = OpenAI(base_url=args.url, api_key="EMPTY", timeout=300)

    def judge(i):
        row = data[i]
        output = json.loads((args.run_dir / f"output_{i}.json").read_text())
        prompt = PROMPT.format(question=row["question"], ground_truth=row["answer"][0],
                               student_answer=student_answer(output))
        try:
            text = client.completions.create(model="TIGER-Lab/general-verifier", prompt=prompt,
                                             max_tokens=1024, temperature=0).choices[0].text
        except Exception:  # e.g. prompt longer than the verifier's 4k context
            text = ""
        decisions = re.findall(r"Final Decision:\s*(Yes|No)", text)
        return {"pid": i, "correct": bool(decisions) and decisions[-1] == "Yes", "decision_found": bool(decisions)}

    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(judge, range(len(data))))
    correct = sum(r["correct"] for r in results)
    summary = {
        "scorer": "TIGER-Lab/general-verifier",
        "correct": correct,
        "total": len(results),
        "accuracy": round(100 * correct / len(results), 1),
        "no_decision": sum(not r["decision_found"] for r in results),
        "correct_pids": [r["pid"] for r in results if r["correct"]],
    }
    (args.run_dir / "general_verifier_scores.json").write_text(json.dumps(summary, indent=1))
    print(f"{args.run_dir.name}: {correct}/{len(results)} = {summary['accuracy']}% (no decision: {summary['no_decision']})")


if __name__ == "__main__":
    main()
