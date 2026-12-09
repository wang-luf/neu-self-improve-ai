# Week 9 Part 2 — run report

All numbers were measured on one reserved node (8× NVIDIA B200, 183 GB each,
x86_64, driver 580.173, CUDA 13.0) on 2026-12-08/09. The AgentFlow paper does
not evaluate WebInstruct-verified, so there are no paper reference numbers for
this dataset.

## Results on the WebInstruct-verified test split (1,000 questions)

| System | Local judge (official AgentFlow prompt, Qwen2.5-7B) | general-verifier (dataset's verifier) |
| --- | ---: | ---: |
| 1. Qwen-2.5-7B-Instruct, direct, no tools | 16.5% (165/1000; 27 judge failures) | 25.6% (256/1000) |
| 2. AgentFlow, base planner | 16.2% (162/1000; 15) | 30.4% (304/1000) |
| 3. AgentFlow, Part 1 Flow-GRPO planner (generic NQ + DeepMath data) | 15.2% (152/1000; 15) | 29.8% (298/1000) |
| 4. AgentFlow, Part 2 Flow-GRPO planner (WebInstruct train data) | **16.6%** (166/1000; 23) | **32.1%** (321/1000) |

Paired comparisons on the same 1,000 questions (exact McNemar test;
`analysis.txt`):

| Comparison | Local judge: gained / lost | p | general-verifier: gained / lost | p |
| --- | ---: | ---: | ---: | ---: |
| 2 vs 1 (AgentFlow vs direct) | +94 / −97 | 0.89 | **+165 / −117** | **0.005** |
| 3 vs 2 (Part 1 planner vs base) | +85 / −95 | 0.50 | +116 / −122 | 0.75 |
| 4 vs 2 (Part 2 planner vs base) | +87 / −83 | 0.82 | +146 / −129 | 0.34 |
| 4 vs 3 (task-specific vs generic training) | +91 / −77 | 0.32 | +142 / −119 | 0.17 |

Two scorers are reported because neither is clean:

- **Local judge**: the official AgentFlow judge prompt answered by the local
  Qwen2.5-7B-Instruct (as in Part 1, and the same judge that produced the
  training reward). It reads the whole final output and extracts the answer
  itself; it is strict and misses correct answers inside AgentFlow's long
  summaries. Judge failures (replies that still exceeded 4,096 tokens) count
  as incorrect and are listed.
- **general-verifier**: [TIGER-Lab/general-verifier](https://huggingface.co/TIGER-Lab/general-verifier),
  the verifier released with WebInstruct-verified, given the last
  `<answer>` block. It is more lenient (spot checks found it accepting some
  multiple-choice replies that never state a letter).

The two scorers agree on 79–85% of questions; conclusions below are only drawn
where both point the same way.

Local-judge accuracy by category (categories with ≥ 20 questions):

| Category | n | 1. Direct | 2. AgentFlow base | 3. Part 1 planner | 4. Part 2 planner |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mathematics | 351 | 0.174 | 0.134 | 0.131 | 0.131 |
| Physics | 246 | 0.102 | 0.187 | 0.167 | 0.163 |
| Business | 102 | 0.157 | 0.157 | 0.127 | 0.147 |
| Chemistry | 95 | 0.168 | 0.189 | 0.126 | 0.263 |
| Finance | 62 | 0.129 | 0.194 | 0.145 | 0.145 |
| Economics | 39 | 0.256 | 0.179 | 0.205 | 0.308 |
| Other | 33 | 0.303 | 0.121 | 0.212 | 0.121 |
| History | 22 | 0.318 | 0.182 | 0.273 | 0.136 |
| Biology | 21 | 0.143 | 0.000 | 0.190 | 0.190 |

### Findings

1. **AgentFlow vs direct inference depends on the scorer.** With the
   dataset's own verifier AgentFlow is clearly better (25.6% → 30.4%,
   p = 0.005); with the strict local judge the two are tied (16.5% vs 16.2%).
   By category, AgentFlow helps on computation-heavy physics, finance and
   chemistry questions (Python tool) and hurts on mathematics and
   knowledge-style categories, where the planner's extra steps add errors and
   the local Wikipedia snapshot rarely helps.
2. **Task-specific Flow-GRPO (4) is the best system under both scorers**, and
   beats the generic Part 1 planner (3) under both (+14 and +23 questions), as
   the assignment hypothesised. None of the planner-vs-planner differences is
   statistically significant at this budget (p = 0.17–0.82), so this is a
   consistent direction, not a demonstrated gain.
3. **Generalisation of Part 1 training (3 vs 2):** the generic Part 1 planner
   is no better than the base planner on this new task (−10 / −6 questions,
   not significant). Part 1's adapter barely changed the policy (lr 1e-6), so
   this mainly reflects that Part 1 training had little effect, not that
   Flow-GRPO fails to transfer.

## Training (Flow-GRPO, LoRA, Part 2 planner)

| Setting | Value |
| --- | --- |
| Base model / trained module | Qwen2.5-7B-Instruct / planner only, LoRA r=16, alpha=32 |
| Data | 512 rows sampled (seed 42) from the WebInstruct-verified `train` split after removing 56 rows duplicated in `test` |
| Batch | 8 prompts × 8 rollouts per step, GRPO advantages, KL loss 0.001, **lr 1e-5** |
| Agent | max 3 planner steps per rollout, train temperature 0.7, test temperature 0.0 |
| Steps | 25 |
| Validation | 64 held-out WebInstruct train rows, before training and every 10 steps |
| Runtime | 4 h 57 min wall (mean 659 s/step) on GPU 0 |

| Steps | 1–5 | 6–10 | 11–15 | 16–20 | 21–25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean training reward | 0.252 | 0.181 | 0.149 | 0.183 | 0.252 |

Validation accuracy on the 64 held-out train rows (local judge): 0.241 before
training, 0.254 at step 20, 0.266 at step 25 (step 10's validation ran while
the fixed-module server was down and was discarded). The training reward dips
in the middle of the run and recovers by the end, so there is **no sustained
upward trend** in 25 steps; the per-step reward mostly reflects which 8
questions were drawn. With lr 1e-5 the adapter did move: the trained `lora_B`
matrices have a mean norm of 0.030, about 10× Part 1's 0.003, and the KL loss
rose from 0.0004 to 0.0015 (max 0.0031). Policy entropy and response length
stayed stable (no collapse).

![reward curve](reward_curve.png)

Per-step metrics: `training_metrics.csv`. Final adapter:
`flowgrpo-webinstruct-step25/lora_adapter/` (77 MB).

## Runtime and GPU use

| Job | GPU(s) | Time |
| --- | --- | --- |
| Environment (official wheels) and data | — | ≈ 25 min |
| Smoke run (1 step) | 0 (+1, 3) | 18 min |
| Failed first training attempt (see below) | 0 | 1 h 28 min, discarded |
| Part 2 Flow-GRPO training, 25 steps | 0; fixed modules on 1, retriever on 3 | 4 h 57 min |
| Direct baseline, 1,000 questions | 5 | 12 min 42 s |
| AgentFlow base / Part 1 planner (during training) | planner 2, fixed modules 4 | ≈ 1 h 40 min / 1 h 32 min |
| AgentFlow Part 2 planner (three identical server pairs) | 0, 1, 2, 4, 5, 7 | 15 min (04:47–05:02 UTC) |
| Scoring | judge 6, general-verifier 7 | ≈ 5 min per run per scorer |

The evaluations of systems 1–3 ran on separate GPUs and servers while the
Part 2 planner was training; they do not depend on it. The Part 2 evaluation
split the 1,000 questions over three server pairs with identical settings.

## Problems and how they were handled

1. **Fixed-module vLLM server crashes.** The vLLM engine core serving the
   fixed modules for training (GPU 1) disappeared three times without any error
   in its log (once caused by `ray stop --force`, twice at the end of a training
   step after minutes of a single long generation). The first training attempt
   stalled for 60 min and failed at step 3; it was discarded and training was
   restarted from scratch with a watchdog that probes the server with a real
   generation every 20 s and restarts it (one restart during the final run, at
   step 10; that step's validation ran during the outage and was discarded).
   The root cause was not found.
2. **Runaway judge replies.** A few structured judge replies ran to the 32k
   context and timed out the scorer. The local judge now caps replies at 1,024
   tokens, retries once at 4,096, and counts a remaining failure as incorrect.
   All four systems were scored with this same judge on a dedicated server.
3. `kernels` 0.19 (pulled in by `transformers`) requires a newer
   `huggingface_hub`; pinned to `kernels>=0.6.1,<0.7` as transformers 4.53.3
   specifies.

## Limitations

- **Small, noisy training run**: 25 steps × 8 prompts on 512 rows, one seed;
  the 64-question validation set has a standard error of about ±0.055.
- **Scorers**: a 7B judge and a 1.5B verifier, both imperfect (see above).
  The training reward used the 7B judge.
- **Tools**: local 2018 Wikipedia search, and a Python tool whose code is
  written by the same 7B model; no live web search.
- **No paper reference** exists for this dataset; Part 1's caveats about
  substituted modules apply.
