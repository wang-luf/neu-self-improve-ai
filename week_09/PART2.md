# Week 9 Part 2 — AgentFlow on a new 2025 dataset (WebInstruct-verified)

Part 2 trains Flow-GRPO on the train split of a dataset that the AgentFlow
paper does not use, and evaluates four systems on its test split:

1. Qwen-2.5-7B-Instruct, direct inference (no tools).
2. AgentFlow with the base planner (no Flow-GRPO).
3. AgentFlow with the Part 1 Flow-GRPO planner (trained on generic NQ + DeepMath data).
4. AgentFlow with the Part 2 Flow-GRPO planner (trained on the new dataset's train split).

| System | Local judge | general-verifier |
| --- | ---: | ---: |
| 1. Qwen-2.5-7B-Instruct, direct | 16.5% | 25.6% |
| 2. AgentFlow, base planner | 16.2% | 30.4% |
| 3. AgentFlow, Part 1 Flow-GRPO planner | 15.2% | 29.8% |
| 4. AgentFlow, Part 2 Flow-GRPO planner | **16.6%** | **32.1%** |

AgentFlow beats direct inference under the dataset's verifier (p = 0.005);
the Part 2 planner is the best system under both scorers and beats the Part 1
planner under both, but the planner differences are not statistically
significant at 25 steps. Full analysis: [`part2/RUN_REPORT.md`](part2/RUN_REPORT.md).

## Dataset

[TIGER-Lab/WebInstruct-verified](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified)
(General-Reasoner, released April 2025): university-level reasoning questions
in mathematics, physics, chemistry, business, finance, economics and other
fields, each with a short verifiable answer (float, expression, multiple
choice, integer, string, ...). Splits: `train` 228,736 rows, `test` 1,000 rows.

`data/prepare_webinstruct.py` (seed 42):

- removes the 56 train questions whose text also appears in the test split;
- samples 512 train rows for Flow-GRPO and 64 disjoint train rows for
  validation during training;
- writes the full 1,000-row test split to `test/webinstruct/data/data.json`
  in AgentFlow's benchmark format. The test split is used only for the final
  evaluation (no training, tuning or checkpoint selection).

## What changed from Part 1

| Item | Part 1 | Part 2 |
| --- | --- | --- |
| Hardware | 4× GB300 (aarch64) | 8× B200 (x86_64); official pinned wheels, no source builds or eager-mode workarounds |
| Training data | 256 NQ + DeepMath rows | 512 WebInstruct-verified train rows |
| Validation during training | AIME24 (30) | 64 held-out WebInstruct train rows |
| Prompts per step × rollouts | 4 × 8 | 8 × 8 |
| LoRA learning rate | 1e-6 (official full-fine-tuning value) | 1e-5 |
| Steps | 25 | 25 |
| Config | `train/config.assignment.yaml` | `train/config.part2.yaml` |

Everything else (local Qwen2.5-7B modules, local wiki-18 search, local judge
for the training reward, LoRA r=16/alpha=32 on the planner, the LoRA fixes) is
unchanged from Part 1.

Additional code changes for Part 2 (all small):

- `test/bamboogle/run_assignment.sh` takes `TASK` (default `bamboogle`), so
  the same runner evaluates `test/webinstruct`.
- `agentflow/agentflow/engine/factory.py`: the default vLLM endpoint for
  fixed modules can be overridden with `VLLM_BASE_URL`, so evaluations use
  their own server instead of the one serving training rollouts.
- `agentflow/agentflow/engine/local_judge.py`: judge replies are capped at
  1,024 tokens (retried once at 4,096) with a request timeout; a remaining
  failure counts as incorrect and is logged. Without the cap a few judge
  replies ran to the 32k context and crashed the scorer.
- `test/score_general_verifier.py`: second scorer using
  [TIGER-Lab/general-verifier](https://huggingface.co/TIGER-Lab/general-verifier),
  the verifier released with WebInstruct-verified.

## Run it

```bash
cd week_09/agentflow
python data/prepare_webinstruct.py
# services (see ../README.md): fixed modules on :8000 for training, wiki-18 retriever on :8002
AGENTFLOW_CONFIG=train/config.part2.yaml python train/rollout.py       # terminal A
AGENTFLOW_CONFIG=train/config.part2.yaml python train/train_agent.py   # terminal B
```

Evaluation (separate servers: planner with both adapters on :8001, fixed
modules on :8010, judge on :8011, general-verifier on :8020):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001 --enable-lora --max-lora-rank 16 \
  --lora-modules week9-part1=../results/flowgrpo-step25/lora_adapter week9-part2=../part2/flowgrpo-webinstruct-step25/lora_adapter
python evaluate_direct.py --data test/webinstruct/data/data.json --output test/webinstruct/results/Qwen-direct
export VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_BASE_URL=http://localhost:8011/v1
for run in "AgentFlow-base Qwen/Qwen2.5-7B-Instruct" "AgentFlow-part1-step25 week9-part1" "AgentFlow-part2-step25 week9-part2"; do
  set -- $run; TASK=webinstruct LABEL=$1 MODEL_NAME=$2 BASE_URL=http://localhost:8001/v1 PARALLEL=16 \
    bash test/bamboogle/run_assignment.sh
done
cd test && python score_general_verifier.py webinstruct/data/data.json webinstruct/results/<LABEL>
```
