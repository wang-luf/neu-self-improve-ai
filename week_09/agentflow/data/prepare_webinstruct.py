"""Prepare TIGER-Lab/WebInstruct-verified (2025) for Week 9 Part 2.

- Training rows: a deterministic sample of the dataset's `train` split, written in
  the same parquet schema as AgentFlow's combined_train.parquet.
- Validation rows: a disjoint sample of `train`, used only to monitor training.
- Test rows: the full `test` split (1,000 questions), written in the JSON format
  of AgentFlow's test/<task>/data/data.json. Never used for training or
  checkpoint selection.
Train questions whose text also appears in the test split are removed first.

Usage: python data/prepare_webinstruct.py [--train-rows 512] [--val-rows 64] [--seed 42]
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUTPUT_FORMAT = ("When ready, output the final answer enclosed in <answer> and </answer> tags. "
                 "Do not generate any content after the </answer> tag.")


def norm(text):
    return " ".join(str(text).lower().split())


def to_train_rows(rows, source):
    return pd.DataFrame([{
        "id": str(r["id"]),
        "question": r["question"],
        "chain": "",
        "result": str(r["answer"]),
        "source": source,
        "extra_info": {"ground_truth": str(r["answer"]), "idx": i},
    } for i, r in enumerate(rows)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-rows", type=int, default=512)
    parser.add_argument("--val-rows", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_dataset("TIGER-Lab/WebInstruct-verified", split="train")
    test = load_dataset("TIGER-Lab/WebInstruct-verified", split="test")
    test_questions = {norm(q) for q in test["question"]}
    candidates = [i for i, q in enumerate(train["question"]) if norm(q) not in test_questions]
    random.Random(args.seed).shuffle(candidates)
    train_rows = [train[i] for i in candidates[: args.train_rows]]
    val_rows = [train[i] for i in candidates[args.train_rows: args.train_rows + args.val_rows]]

    Path("data/train").mkdir(parents=True, exist_ok=True)
    Path("data/val").mkdir(parents=True, exist_ok=True)
    to_train_rows(train_rows, "webinstruct").to_parquet("data/train/webinstruct_train.parquet")
    to_train_rows(val_rows, "webinstruct_val").to_parquet("data/val/webinstruct_val.parquet")

    test_dir = Path("test/webinstruct/data")
    test_dir.mkdir(parents=True, exist_ok=True)
    test_rows = [{
        "pid": str(i),
        "idx": i,
        "id": str(r["id"]),
        "question": r["question"],
        "query": r["question"] + "\n" + OUTPUT_FORMAT,
        "answer": [str(r["answer"])],
        "answer_type": r["answer_type"],
        "category": r["category"],
        "difficulty": r["difficulty"],
    } for i, r in enumerate(test)]
    (test_dir / "data.json").write_text(json.dumps(test_rows, indent=1, ensure_ascii=False))

    manifest = {
        "dataset": "TIGER-Lab/WebInstruct-verified",
        "train_split_rows": len(train),
        "train_rows_removed_as_test_duplicates": len(train) - len(candidates),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "seed": args.seed,
        "train_answer_types": pd.Series([r["answer_type"] for r in train_rows]).value_counts().to_dict(),
        "test_answer_types": pd.Series([r["answer_type"] for r in test]).value_counts().to_dict(),
        "test_categories": pd.Series([r["category"] for r in test]).value_counts().to_dict(),
    }
    Path("data/webinstruct_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
