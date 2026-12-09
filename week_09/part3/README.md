# Week 9 Part 3: weight-space programming

Part 3 has four pieces:

1. A replication of Experiment 5 of *Sparks of Weight-Space Programming* (Takehi et al., MIT, Nov 2026) on the five Week 5/7 environments. Claude stands in for GPT-6 Astra.
2. A sixth environment, on which the one-shot weight program loses to PPO.
3. A PPO + LoRA trainer that teaches an open 7B model to write networks from scratch. It completed one full step.
4. Extra credit: the WeightCode SCAN experiment, run on CPU.

The slides are in [`slides/week09_part3_slides.pptx`](slides/week09_part3_slides.pptx).

Every number in this README was measured on the reserved node (8× B200, but all of Parts 3.1, 3.2 and 3.4 ran on CPU) on 2026-12-08/09, unless it is explicitly labelled as a paper value.

## 1–2. Claude as Astra vs. PPO

| Environment | PPO seed 7 | PPO seed 17 | PPO seed 27 | **Claude weight program** | Winner |
| --- | ---: | ---: | ---: | ---: | --- |
| CliffWalking-v1 | −208.22 | −207.82 | −206.04 | **−13.00** (goal in all 1,000 episodes, 13 steps) | Claude |
| Taxi-v4 | −201.11 | −201.13 | −201.26 | **7.87 ± 2.62** (every passenger delivered) | Claude |
| CartPole-v1 | 167.88 | 139.66 | 172.03 | **200.00** (never falls) | Claude |
| MountainCar-v0 | −200.00 | −200.00 | −200.00 | **−128.69 ± 31.08** (100% reach the flag) | Claude |
| Acrobot-v1 | −200.00 | −200.00 | −200.00 | **−86.27 ± 27.85** (98.1% swing up) | Claude |
| **FrozenLake8x8-v1** (sixth) | **0.85** | **0.84** | **0.85** | 0.10 ± 0.29 | **PPO** |

### Protocol

- **Scoring.** Mean return over 1,000 episodes, with actions sampled from the softmax as in Experiment 5. Episodes are capped at 200 steps, as in Week 7, and use reset seeds 0–999 for every policy. Source: [`evaluate.py`](evaluate.py); raw numbers in [`results/part3_scores.json`](results/part3_scores.json) and [`results/part3_scores_frozenlake.json`](results/part3_scores_frozenlake.json).
- **PPO.** PPO is the Week 7 code ([`week_07/ppo.py`](week_07/ppo.py)) with its original hyperparameters and seeds 7/17/27, retrained here. The only change is that the trained models are now saved: a diff against the unmodified copy [`week_07/ppo_original.py`](week_07/ppo_original.py) shows only the checkpoint saving and the extra `--envs` choice. The retraining reproduces the Week 7 summary exactly, for example CartPole 164.35 ± 21.27 and CliffWalking −207.26 ± 1.51.
- **Weight programs.** Claude's weight programs ([`weight_programs.py`](weight_programs.py)) write the *same* actor network (obs → 64 → 64 → actions, tanh, Week 7 observation encoding) starting from all zeros. They use no training, no gradients, no environment rollouts and no search. Each program was written once from the environment's rules and source code, and scored once.
  - The tabular programs (CliffWalking, Taxi, FrozenLake) are expanded state by state from a hand-written rule by `table_network`. This enumerates states; it never runs the environment.
  - CartPole, MountainCar and Acrobot use a single threshold unit:
    - **CartPole:** an LQR-like linear law.
    - **MountainCar:** push with the velocity.
    - **Acrobot:** torque with the sign of θ̇₂, which pumps energy in every step.
  - The programs touch 5–512 of the 4.5k–36k actor weights.

### Why FrozenLake8x8 is the sixth environment

All five Week 5/7 tasks went to Claude, so a sixth environment was needed. FrozenLake8x8-v1 is slippery: every move goes the intended way only 1/3 of the time, and the other 2/3 goes to either side. A good policy needs a long-horizon plan under stochastic transitions, which is value iteration rather than a rule you can write down. This is the same kind of failure as Astra's on MinAtar Seaquest.

- **Claude's program.** It was written once, before any score was seen. It is a one-step look-ahead: avoid actions whose three slip outcomes include a hole, then move toward the goal.
- **Its success probability.** Exact policy evaluation gives 0.108, and the measured success rate is 0.10.
- **The optimum.** Finite-horizon value iteration with a 200-step cap gives 0.913.
  - The optimal policy uses counter-intuitive moves, for example pushing into walls so that slipping cannot reach a hole.
  - The look-ahead instead walks toward the hole cluster on the left.
- **PPO.** Here PPO reaches 0.84–0.85.
  - **Deviation:** PPO got 20,000 episodes per seed instead of Week 7's 500, because at 500 it had not learned yet. The code and hyperparameters are unchanged.
  - Training summaries are in `results/ppo_FrozenLake8x8-v1_seed*/` and logs in `results/logs/`.

### Caveats

- Claude is not GPT-6 Astra.
- The five tasks are much easier than MinAtar.
- PPO at Week 7's 500-episode budget is weak: it never solves MountainCar or Acrobot, and it never reaches the goal in CliffWalking or Taxi. So the 5/5 result says as much about that budget as about weight programming.

## 3. Trainer: an open 7B model as a weight-space programmer

The trainer has three parts:

- [`wsp_env.py`](wsp_env.py): the RL environment and the datasets.
- [`wsp_trainer.py`](wsp_trainer.py): PPO with LoRA.
- [`wsp_report.py`](wsp_report.py): the run summary.

### WSP as an RL environment

| Component | Definition |
| --- | --- |
| Episode | One task. |
| State s₀ | A prompt with the environment's rules and dynamics, its observation encoding, the action meanings, and a blank D → H → H → A tanh MLP with all weights zero. |
| Action | The model's whole answer. At token level each generated token is an action. The answer ends in a sparse weight DSL inside `<weights> … </weights>`: `L1[h,i]=v`, `B3[a]=v`, ranges `a:b`, sets `{i,j,k}`. |
| Transition | The program is **parsed, never executed**, into the blank network's weights. |
| Reward | The network plays K episodes with sampled actions (K = 16 in training, 100 in evaluation). Its mean return R is normalised as `(R − R_blank) / (R_ref − R_blank)` and clipped to [−1, 1.5]. |
| Reference returns | `R_blank` is the return of the all-zero (uniformly random) network. `R_ref` is the value-iteration optimum for grid worlds; 200 / −110 / −80 / −13 / 8 for CartPole / MountainCar / Acrobot / CliffWalking / Taxi. |
| Penalties | −0.5 × the share of unparseable lines; −0.1 for an unclosed block; a reward of −1 if there is no block at all. |
| End | The episode ends after the one program. |

**Check:** Claude's Part 3 programs, converted to the DSL, reproduce their Part 3 returns inside this environment. CliffWalking scores −13.0 with reward 1.00, CartPole 200 with reward 1.00, and the FrozenLake 8x8 optimum comes out as 0.91.

### Datasets

[`data/wsp_train.jsonl`](data/wsp_train.jsonl) and [`data/wsp_eval.jsonl`](data/wsp_eval.jsonl) are generated by `python wsp_env.py` with seed 0. Each row holds the full task spec and the prompt text.

- **Train: 2,048 procedural tasks.**
  - 1,238 grid worlds: random 4x4–7x7 FrozenLake maps, half slippery, 100-step horizon. The two standard maps are excluded.
  - 410 CartPole tasks with randomised gravity, pole length, masses and force.
  - 400 MountainCar tasks with randomised force and gravity.
  - All control tasks have randomly permuted observation inputs and hidden size 32 or 64.
- **Eval: 70 tasks, all held out.**
  - The six Part 3 environments, exactly as scored above. Acrobot, CliffWalking and Taxi are families never seen in training.
  - 64 procedural tasks outside the training distribution: 8x8 maps, CartPole with gravity 12–15 and pole half-length 0.8–1.0, and MountainCar with a stronger engine.

### PPO with LoRA

| Setting | Value |
| --- | --- |
| Policy | Qwen2.5-7B-Instruct, bf16, LoRA r = 16, α = 32 on all attention and MLP projections (40.4M trainable parameters), plus a linear value head on the last hidden state |
| Reference policy | The same model with the adapter disabled |
| Rollouts | 8 tasks × 4 samples, temperature 1, plain softmax sampling, up to 1,536 new tokens |
| Rewards and advantages | Token rewards −β (log π − log π_ref) with β = 0.02, plus the task reward on the last token; GAE with γ = 1, λ = 0.95; whitened advantages |
| Loss | Clipped surrogate (ε = 0.2) + 0.5 × clipped value loss; 2 epochs, minibatch 8, AdamW (lr 1e-5 for LoRA, 1e-4 for the value head), gradient clip 1.0 |

### One full step on one B200

`python wsp_trainer.py --steps 1 --eval-before --eval-after`; metrics, every sampled program and both evaluations are in `results/wsp_run/`, and the log is `results/logs/wsp_trainer.log`.

**The training step** took 98 s in total: 68 s generating, 8 s in the simulator, and the rest on log-prob passes and two PPO epochs.

| Metric | Value |
| --- | ---: |
| Programs | 32 (822 tokens on average) |
| Mean task reward | −0.59 (std 0.37) |
| Answers with a `<weights>` block | 59% |
| Clip fraction | 0.004 |
| Approx. KL | ≈ 0 |
| Gradient norm | 10.5 |

The saved adapter is 155 MB and is not committed.

**Held-out evaluation** (70 tasks, greedy):

| | Before the step | After the step |
| --- | ---: | ---: |
| Mean reward | −0.785 | −0.707 |
| Format OK | 28.6% | 34.3% |
| Time | 756 s | 490 s |

On the six named environments the base model wrote no parseable block at all before the step. After the step it wrote one only for CliffWalking, which returned −2,046, worse than a random policy.

**Diagnostic, not a training signal.** Most base-model answers put the program in a ```` ```weights ```` fence or add `#` comments. Re-scored with those accepted, the mean held-out reward is −0.145 both before and after the step, which is still below the blank network.

The 7B base model cannot yet write useful weights. This run shows that the pipeline works end to end; it is not a trained model, and one step is not expected to improve anything.

## 4. Extra credit: WeightCode SCAN on CPU

*WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming* (Bo Li et al., [arXiv 2611.25476](https://arxiv.org/abs/2611.25476), code [Gen-Verse/WeightCode](https://github.com/Gen-Verse/WeightCode)). In the paper, a frozen LLM writes an executable weight program that installs a new capability.

**The experiment.** The SCAN add-primitive split. A small transformer (803,975 weights) is trained on SCAN commands in which "jump" appears only alone, so it gets every composed "jump" command wrong.

**The paper's kept program** (`centroid_meanrow_floor.py`, NumPy only):

1. It moves the jump embedding to the centroid of the walk/look/run embeddings.
2. It adds an I_JUMP output row equal to the mean of their rows, plus a bias placed below the old commands' identity margin.

**What I ran (all on CPU):**

1. `weightcode reproduce scan` (75 s). It reruns the published program on the published network and checks the result against the paper.
2. **New: program reuse on independently trained networks.**
   - I trained SCAN networks with the repository's fixed recipe (`scripts/train_scan.py`, size step 0: d 128, 4 layers, 800 epochs) on CPU with seeds 100 (the paper's seed), 101 and 102.
   - I applied the same program, unchanged and with no LLM call, to each of them ([`wc_scan_reuse.py`](wc_scan_reuse.py)).
   - I scored each network on the paper's held-out test split: 2,568 new commands and 1,000 old ones, rebuilt from SCAN's files and checked against the paper's hash.

| Network | New "jump" commands, EM before → after | Old commands, EM before → after | Weights changed | Jump-slot accuracy | Other-slot accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper network (seed 100, authors' GPU training), `reproduce scan` | 0.0% → **99.8%** | 99.6% → 99.6% | 257 | 99.95% | 99.997% |
| Retrained here on CPU, seed 100 | 0.0% → **69.9%** | 100% → 100% | 257 | 99.98% | 98.2% |
| Retrained here on CPU, seed 101 | 0.0% → **36.5%** | 100% → 100% | 257 | 54.9% | 100% |
| Retrained here on CPU, seed 102 | 0.0% → **99.6%** | 100% → 100% | 257 | 99.9% | 100% |

EM is exact match. Each retrained network took about 49 min of CPU training (36,800 steps) and passed the repository's gate with 99.7% on the 1,000 old selection commands. The CPU-trained seed-100 network is not bit-identical to the paper's GPU-trained one. Raw results: [`results/weightcode_reproduce_scan_result.json`](results/weightcode_reproduce_scan_result.json) and [`results/weightcode_scan_reuse.json`](results/weightcode_scan_reuse.json).

**Paper value:** 0.0% → 99.8% on new commands, +0.00 points on old commands, 257 weights changed.

### Findings

1. **The paper's headline result reproduces exactly.** The rerun program rebuilds the published edited network bit for bit (same sha256). It moves new "jump" commands from 0.0% to 99.8% with no change on old commands, using 257 weight changes. My direct application of the program in `wc_scan_reuse.py` gives the same network.
2. **Reusing the program across seeds of the same recipe works only partly.** It recovers 99.6%, 69.9% and 36.5% of the possible gain on three new networks; the paper reports 83–110% for reuse across ViTs. It never breaks an old command (0 broken on every network), so the program's safety margin carries over even when its gain does not.
3. **The two failures have different causes, which the slot-level diagnostic separates:**
   - **Retrained seed 100: the centroid assumption fails.** Jump slots are almost always right (99.98%), but placing "jump" at the centroid of walk/look/run changes how the network computes the command's structure: 1.8% of the other output slots go wrong, and every failed command has a non-jump error. The program's hypothesis that the network is near-linear in the walk/look/run identity plane holds for the paper's network but not for this one.
   - **Seed 101: the bias rule fails.** The structure is perfect, but the I_JUMP bias is set at 0.9 × the *minimum* identity margin over all jump-free commands. One outlier slot in this network has a margin of 2.47 (its 1st percentile is 11.2), so the bias falls to 2.2, below the typical jump-slot asymmetry, and I_JUMP wins only 54.9% of jump slots.

   Both are failures of statistics the program measures on the network it was written for. A per-network LLM session, as the paper uses, would have to re-derive them.

## Files

| Path | What |
| --- | --- |
| `week_07/ppo.py` | Week 7 PPO, plus checkpoint saving and FrozenLake as an allowed environment |
| `weight_programs.py` | Claude's one-shot weight programs; `python weight_programs.py` writes `checkpoints/wsp/` |
| `evaluate.py` | One scoring protocol for PPO checkpoints and weight programs |
| `checkpoints/ppo/`, `checkpoints/wsp/` | The 18 PPO actors (small MLPs) and the 6 weight programs as state dicts |
| `wsp_env.py`, `wsp_trainer.py`, `wsp_report.py` | WSP environment, datasets, PPO + LoRA trainer, run summary |
| `data/` | WSP train/eval task sets |
| `wc_scan_reuse.py` | Extra credit: published WeightCode program on newly trained SCAN networks |
| `results/` | All scores, PPO summaries and logs, the WSP run (metrics, every sampled program, before/after evaluations), WeightCode results |
| `slides/` | The four-slide deck and its generator (`node build.js`) |

Environment: Python 3.12, torch 2.15.0+cu132, gymnasium 1.4.0, transformers 4.57.6, peft 0.22.0. WeightCode used its own locked environment (Python 3.14).

### Reproduce

```bash
python week_07/ppo.py --episodes 500 --checkpoint-dir checkpoints/ppo --output-dir results/ppo_<env> --envs <env>
python week_07/ppo.py --episodes 20000 --seeds <s> --envs FrozenLake8x8-v1 --checkpoint-dir checkpoints/ppo --output-dir results/ppo_FrozenLake8x8-v1_seed<s>
python weight_programs.py && python evaluate.py && python evaluate.py --envs FrozenLake8x8-v1 --out results/part3_scores_frozenlake.json
python wsp_env.py                                   # datasets + environment check
CUDA_VISIBLE_DEVICES=0 python wsp_trainer.py --steps 1 --eval-before --eval-after --out runs/wsp_ppo
python wsp_report.py runs/wsp_ppo
```

## Sources

- Sparks of Weight-Space Programming (blog): https://rikiyat.github.io/blog/weight-space-programming/
- WeightCode: https://arxiv.org/abs/2611.25476 and https://github.com/Gen-Verse/WeightCode
- SCAN: https://github.com/brendenlake/SCAN
