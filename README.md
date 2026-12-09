# neu-self-improve-ai

Course experiments are organized by week:

- `week_01/` — SPADE-inspired power-grid environment design loop.
- `week_02/` — policy iteration for a minimal power-grid MDP.
- `week_05/` — [Week 5 assignment notebook](week_05/policy_gradient_comparison.ipynb): locally run Jupyter notebook with all code, saved outputs, and five comparison charts for REINFORCE, REINFORCE with baseline, and one-step Actor–Critic.
- `week_07/` — PPO implementation and experiment; see [week_07/README.md](week_07/README.md).

## Week 9 Final Project Part 1 — AgentFlow on Bamboogle (`week_09`)

The repository includes the AgentFlow implementation, 1-step training smoke,
25-step Flow-GRPO LoRA run, all 125-question Bamboogle outputs, the adapter,
logs, and a run report. See [the Week 9 report](week_09/results/RUN_REPORT.md)
and [source provenance](week_09/SOURCE_PROVENANCE.md).

| System | Local judge | Rule EM | Paper |
| --- | ---: | ---: | ---: |
| Qwen-2.5-7B-Instruct, direct | 9.6% | 6.4% | 12.0% |
| AgentFlow, base planner | 28.8% | 14.4% | 58.4% |
| AgentFlow, Flow-GRPO LoRA (25 steps) | 29.6% | 12.8% | 69.6% |

The 25-step run did not show a measurable Flow-GRPO gain over the base
planner; the report explains the reward trend and deviations from the paper.

## Week 9 Final Project Part 2 — AgentFlow on WebInstruct-verified

Part 2 includes a 25-step Flow-GRPO LoRA run, four 1,000-question evaluation
sets, paired scorer analysis, training artifacts and the run report. See
[assignment notes](week_09/PART2.md) and
[Part 2 report](week_09/part2/RUN_REPORT.md).

| System | Local Qwen judge | general-verifier |
| --- | ---: | ---: |
| Direct Qwen | 16.5% | 25.6% |
| AgentFlow base planner | 16.2% | 30.4% |
| Part 1 planner | 15.2% | 29.8% |
| Part 2 task-trained planner | 16.6% | 32.1% |

The report notes that the task-trained planner leads numerically but the
planner-to-planner differences are not statistically significant.

## Week 9 Final Project Part 3 — weight-space programming

The Part 3 report includes five Week 5/7 environments and a sixth FrozenLake
case, the one-step Qwen2.5-7B PPO+LoRA WSP trainer, CPU WeightCode/SCAN extra
credit, and the four-slide presentation. See [the report](week_09/part3/README.md)
and [the PPT](week_09/part3/slides/week09_part3_slides.pptx). The Astra comparison
uses Claude as a proxy, as disclosed in the report.
