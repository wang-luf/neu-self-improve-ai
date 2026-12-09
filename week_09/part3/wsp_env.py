"""Weight-space programming (WSP) as a reinforcement-learning environment (Part 3, deliverable 3).

One RL episode is one task:

- state s0: a prompt that specifies a control task (rules and dynamics of the environment,
  observation encoding, action meanings) and a blank policy network
  (D -> H -> H -> A tanh MLP, every weight zero);
- action: the full text the language model writes, ending in a weight program in a small
  sparse DSL (`L1[h,i]=v`, ranges `a:b`, sets `{i,j,k}`); at token level every generated
  token is an action;
- transition: the program is parsed (never executed) into the weights of the blank network;
- reward: the network plays K episodes of the target environment with actions sampled
  from its softmax; the mean return is normalised so that the blank network scores 0 and a
  reference optimum scores 1, minus format penalties. The episode then ends.

The same module builds the training and evaluation task sets (`build_datasets`) and checks
the environment by scoring the Part 3 weight programs written by Claude (`__main__`).
"""

from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

sys.path.insert(0, str(Path(__file__).resolve().parent / "week_07"))
from ppo import encode_observation  # noqa: E402  (Week 7 observation encoding)

MAX_ABS_WEIGHT = 1000.0
FORMAT_FAILURE = -1.0

SYSTEM_PROMPT = """You are a weight-space programmer. You write the weights of a small policy network directly, so that the network controls an environment well without any training.

The network is x (D inputs) -> h1 = tanh(L1 x + B1) (H units) -> h2 = tanh(L2 h1 + B2) (H units) -> logits = L3 h2 + B3 (A actions); the action is sampled from softmax(logits). Shapes: L1 is H x D, L2 is H x H, L3 is A x H. Every weight starts at 0 (a uniformly random policy).

Write only the weights that should be nonzero, one assignment per line, inside <weights> and </weights>:
  L1[h,i]=v  L2[h,k]=v  L3[a,k]=v  B1[h]=v  B2[h]=v  B3[a]=v
An index is an integer, a range a:b (a to b-1) or a set {i,j,k}; L1[2,{0,5,9}]=3 sets three weights. Values must lie in [-1000, 1000]. Later lines overwrite earlier ones.

Two useful patterns:
1. Lookup table for one-hot inputs: for each action a, L1[a,{states where a is the right action}]=3, L2[a,a]=3, L3[a,a]=20.
2. Threshold controller: to choose action p when w.x > 0 and action n otherwise, L1[0,i]=g*w_i for each input i (large gain g), L2[0,0]=3, L3[p,0]=20, L3[n,0]=-20, and B3[a]=-20 for every other action a.

Reason briefly, then write the <weights> block."""


# ----------------------------------------------------------------------------- environment text
FROZEN_ACTIONS = "0 = LEFT, 1 = DOWN, 2 = RIGHT, 3 = UP"
CARTPOLE_INPUTS = ["x / 4.8 (cart position, m)", "x_dot / 5 (cart velocity, m/s)",
                   "theta / 0.42 (pole angle from vertical, rad, positive = leaning right)",
                   "theta_dot / 5 (pole angular velocity, rad/s)"]
MOUNTAINCAR_INPUTS = ["position / 1.8", "velocity / 0.14"]
ACROBOT_INPUTS = ["cos(theta1)", "sin(theta1)", "cos(theta2)", "sin(theta2)",
                  "theta1_dot / (4 pi)", "theta2_dot / (9 pi)"]


def describe_inputs(names: list[str], perm: list[int] | None) -> str:
    order = perm if perm is not None else list(range(len(names)))
    return "\n".join(f"  input {i} = {names[j]}" for i, j in enumerate(order))


def frozen_text(desc: list[str], slippery: bool, horizon: int) -> str:
    n_rows, n_cols = len(desc), len(desc[0])
    grid = "\n".join(f"  row {r}: {line}" for r, line in enumerate(desc))
    slip = ("Slippery ice: the agent moves in the intended direction with probability 1/3 and in each of the two "
            "perpendicular directions with probability 1/3 (never backwards)." if slippery
            else "The floor is not slippery: the agent always moves in the intended direction.")
    return (f"Environment: grid world with {n_rows} rows (0 = top) and {n_cols} columns (0 = left).\n"
            f"Map (S start, F frozen floor, H hole, G goal):\n{grid}\n"
            f"Actions: {FROZEN_ACTIONS}. A move into the border leaves the agent in place.\n{slip}\n"
            f"Reward: +1 when the agent reaches G, 0 otherwise. The episode ends at G, in a hole, or after {horizon} steps.\n"
            f"Observation: one-hot vector of length {n_rows * n_cols}; the input index of cell (row, col) is row * {n_cols} + col.")


def cartpole_text(p: dict, perm: list[int] | None) -> str:
    return ("Environment: cart-pole. A pole is hinged on a cart that moves on a frictionless track; keep it upright.\n"
            f"Physics (Euler integration, dt = 0.02 s): gravity g = {p['gravity']:.3f}, cart mass {p['masscart']:.3f}, "
            f"pole mass {p['masspole']:.3f}, pole half-length l = {p['length']:.3f}, push force F = {p['force_mag']:.3f}.\n"
            "  M = cart mass + pole mass; temp = (f + pole_mass * l * theta_dot^2 * sin(theta)) / M\n"
            "  theta_acc = (g sin(theta) - cos(theta) temp) / (l (4/3 - pole_mass cos(theta)^2 / M))\n"
            "  x_acc = temp - pole_mass * l * theta_acc * cos(theta) / M\n"
            "Actions: 0 = push left (f = -F), 1 = push right (f = +F).\n"
            "Reward: +1 per step. The episode ends when |theta| > 12 degrees, |x| > 2.4, or after 200 steps. "
            "The start state is uniform in [-0.05, 0.05]^4.\n"
            f"Observation ({len(CARTPOLE_INPUTS)} inputs):\n{describe_inputs(CARTPOLE_INPUTS, perm)}")


def mountaincar_text(p: dict, perm: list[int] | None) -> str:
    return ("Environment: mountain car. An underpowered car sits in a valley and must reach the hilltop at position >= 0.5.\n"
            f"Dynamics per step: velocity += (action - 1) * {p['force']:.5f} - cos(3 * position) * {p['gravity']:.5f}; "
            "velocity is clipped to [-0.07, 0.07]; position += velocity, clipped to [-1.2, 0.6] "
            "(velocity is set to 0 at the left wall). The start position is uniform in [-0.6, -0.4] with velocity 0.\n"
            "Actions: 0 = accelerate left, 1 = no push, 2 = accelerate right.\n"
            "Reward: -1 per step. The episode ends at the hilltop or after 200 steps.\n"
            f"Observation ({len(MOUNTAINCAR_INPUTS)} inputs):\n{describe_inputs(MOUNTAINCAR_INPUTS, perm)}")


ACROBOT_TEXT = ("Environment: acrobot. Two links (length 1, mass 1, centre of mass 0.5, moment of inertia 1) hang from a fixed "
                "joint; only the joint between the links is actuated. theta1 is the angle of the first link from straight down, "
                "theta2 the angle of the second link relative to the first. Dynamics: Lagrangian two-link pendulum, "
                "g = 9.8, RK4 with dt = 0.2, theta1_dot clipped to [-4 pi, 4 pi] and theta2_dot to [-9 pi, 9 pi].\n"
                "Actions: 0 = torque -1, 1 = torque 0, 2 = torque +1 on the second joint.\n"
                "Reward: -1 per step. The episode ends when the free end is above the bar, "
                "-cos(theta1) - cos(theta1 + theta2) > 1, or after 200 steps. The start state is near hanging down at rest.\n"
                f"Observation (6 inputs):\n{describe_inputs(ACROBOT_INPUTS, None)}")

CLIFF_TEXT = ("Environment: cliff walking, a grid with 4 rows (0 = top) and 12 columns (0 = left). The agent starts at (3, 0); "
              "the goal is (3, 11); cells (3, 1) to (3, 10) are a cliff.\n"
              "Actions: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT. A move into the border leaves the agent in place.\n"
              "Reward: -1 per step; stepping into the cliff gives -100 and returns the agent to the start. "
              "The episode ends at the goal or after 200 steps.\n"
              "Observation: one-hot vector of length 48; the input index of cell (row, col) is row * 12 + col.")

TAXI_TEXT = ("Environment: taxi on a 5 x 5 grid (row 0 = top, column 0 = left) with walls:\n"
             "  +---------+\n  |R: | : :G|\n  | : | : : |\n  | : : : : |\n  | | : | : |\n  |Y| : |B: |\n  +---------+\n"
             "A '|' is a wall between two cells; ':' is open. Landmarks: R = (0, 0), G = (0, 4), Y = (4, 0), B = (4, 3). "
             "The passenger waits at one landmark and wants to go to another.\n"
             "Actions: 0 = SOUTH (down), 1 = NORTH (up), 2 = EAST (right), 3 = WEST (left), 4 = PICKUP, 5 = DROPOFF. "
             "Moving into a wall or the border leaves the taxi in place.\n"
             "Reward: -1 per step, +20 for dropping the passenger at the destination (episode ends), -10 for an illegal "
             "pickup or dropoff. The episode also ends after 200 steps.\n"
             "Observation: one-hot vector of length 500; index = ((taxi_row * 5 + taxi_col) * 5 + passenger) * 4 + destination, "
             "where passenger 0-3 = waiting at R, G, Y, B, passenger 4 = in the taxi, and destination 0-3 = R, G, Y, B.")


# ----------------------------------------------------------------------------- task specs
def frozen_optimum(desc: list[str], slippery: bool, horizon: int) -> float:
    """Finite-horizon value iteration: best success probability from S within the step limit."""
    n_rows, n_cols = len(desc), len(desc[0])
    moves = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
    value = np.zeros((n_rows, n_cols))
    for _ in range(horizon):
        new = np.zeros_like(value)
        for r in range(n_rows):
            for c in range(n_cols):
                if desc[r][c] in "GH":
                    continue
                best = 0.0
                for a in range(4):
                    outcomes = [(a - 1) % 4, a, (a + 1) % 4] if slippery else [a]
                    total = 0.0
                    for b in outcomes:
                        nr = min(max(r + moves[b][0], 0), n_rows - 1)
                        nc = min(max(c + moves[b][1], 0), n_cols - 1)
                        total += 1.0 if desc[nr][nc] == "G" else (0.0 if desc[nr][nc] == "H" else value[nr, nc])
                    best = max(best, total / len(outcomes))
                new[r, c] = best
        value = new
    start = next((r, line.index("S")) for r, line in enumerate(desc) if "S" in line)
    return float(value[start])


def frozen_spec(task_id: str, split: str, desc: list[str], slippery: bool, horizon: int, hidden: int = 64,
                name: str | None = None) -> dict:
    return {"id": task_id, "split": split, "family": "gridworld", "name": name,
            "env_id": "FrozenLake-v1", "make_kwargs": {"desc": desc, "is_slippery": slippery},
            "physics": None, "perm": None, "horizon": horizon, "hidden": hidden,
            "obs_dim": len(desc) * len(desc[0]), "n_actions": 4,
            "high": frozen_optimum(desc, slippery, horizon), "text": frozen_text(desc, slippery, horizon)}


def control_spec(task_id: str, split: str, family: str, physics: dict, perm: list[int] | None, hidden: int,
                 name: str | None = None) -> dict:
    env_id, obs_dim, n_actions, high, text = {
        "cartpole": ("CartPole-v1", 4, 2, 200.0, lambda: cartpole_text(physics, perm)),
        "mountaincar": ("MountainCar-v0", 2, 3, -110.0, lambda: mountaincar_text(physics, perm)),
        "acrobot": ("Acrobot-v1", 6, 3, -80.0, lambda: ACROBOT_TEXT),
    }[family]
    return {"id": task_id, "split": split, "family": family, "name": name, "env_id": env_id, "make_kwargs": {},
            "physics": physics, "perm": perm, "horizon": 200, "hidden": hidden, "obs_dim": obs_dim,
            "n_actions": n_actions, "high": high, "text": text()}


def named_specs() -> list[dict]:
    """The six Part 3 environments exactly as evaluated in deliverables 1-2 (held out from training)."""
    cartpole = {"gravity": 9.8, "masscart": 1.0, "masspole": 0.1, "length": 0.5, "force_mag": 10.0}
    mountaincar = {"force": 0.001, "gravity": 0.0025}
    specs = [
        {"id": "named/CliffWalking-v1", "split": "eval", "family": "cliffwalking", "name": "CliffWalking-v1",
         "env_id": "CliffWalking-v1", "make_kwargs": {}, "physics": None, "perm": None, "horizon": 200, "hidden": 64,
         "obs_dim": 48, "n_actions": 4, "high": -13.0, "text": CLIFF_TEXT},
        {"id": "named/Taxi-v4", "split": "eval", "family": "taxi", "name": "Taxi-v4", "env_id": "Taxi-v4",
         "make_kwargs": {}, "physics": None, "perm": None, "horizon": 200, "hidden": 64, "obs_dim": 500,
         "n_actions": 6, "high": 8.0, "text": TAXI_TEXT},
        control_spec("named/CartPole-v1", "eval", "cartpole", cartpole, None, 64, "CartPole-v1"),
        control_spec("named/MountainCar-v0", "eval", "mountaincar", mountaincar, None, 64, "MountainCar-v0"),
        control_spec("named/Acrobot-v1", "eval", "acrobot", {}, None, 64, "Acrobot-v1"),
    ]
    standard_8x8 = ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"]
    specs.append(frozen_spec("named/FrozenLake8x8-v1", "eval", standard_8x8, True, 200, 64, "FrozenLake8x8-v1"))
    return specs


STANDARD_MAPS = {("SFFF", "FHFH", "FFFH", "HFFG"),
                 ("SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG")}


def sample_task(rng: np.random.Generator, split: str, index: int, seen_maps: set) -> dict:
    """Training: gridworlds 4x4-7x7, CartPole and MountainCar with randomised physics and permuted inputs.
    Held-out evaluation: 8x8 gridworlds and physics outside the training ranges (plus the named tasks)."""
    family = rng.choice(["gridworld", "cartpole", "mountaincar"], p=[0.6, 0.2, 0.2])
    hidden = int(rng.choice([32, 64]))
    task_id = f"{split}/{index:05d}"
    if family == "gridworld":
        while True:
            size = int(rng.integers(4, 8)) if split == "train" else 8
            desc = generate_random_map(size=size, p=float(rng.uniform(0.7, 0.9)), seed=int(rng.integers(2**31)))
            if tuple(desc) not in STANDARD_MAPS and tuple(desc) not in seen_maps:
                seen_maps.add(tuple(desc))
                break
        slippery = bool(rng.random() < 0.5)
        return frozen_spec(task_id, split, desc, slippery, 100, hidden)
    perm = [int(i) for i in rng.permutation(4 if family == "cartpole" else 2)]
    if family == "cartpole":
        if split == "train":
            physics = {"gravity": rng.uniform(8.0, 12.0), "length": rng.uniform(0.3, 0.8), "force_mag": rng.uniform(7.0, 13.0)}
        else:   # extrapolation: stronger gravity and longer poles than in training
            physics = {"gravity": rng.uniform(12.0, 15.0), "length": rng.uniform(0.8, 1.0), "force_mag": rng.uniform(7.0, 13.0)}
        physics.update(masscart=rng.uniform(0.8, 1.2), masspole=rng.uniform(0.05, 0.2))
    else:
        force = rng.uniform(0.0009, 0.0011) if split == "train" else rng.uniform(0.0011, 0.0013)
        physics = {"force": force, "gravity": rng.uniform(0.0023, 0.0027)}
    physics = {k: float(v) for k, v in physics.items()}
    return control_spec(task_id, split, family, physics, perm, hidden)


# ----------------------------------------------------------------------------- environment construction and play
def make_env(spec: dict) -> gym.Env:
    env = gym.make(spec["env_id"], max_episode_steps=spec["horizon"], **spec["make_kwargs"])
    physics, core = spec["physics"] or {}, env.unwrapped
    for key, value in physics.items():
        setattr(core, key, value)
    if spec["family"] == "cartpole" and physics:
        core.total_mass = core.masspole + core.masscart
        core.polemass_length = core.masspole * core.length
    return env


def encode(spec: dict, env: gym.Env, obs) -> np.ndarray:
    base_id = spec["env_id"] if spec["env_id"] != "FrozenLake-v1" else "FrozenLake"
    x = encode_observation(base_id, obs, env.observation_space)
    return x[spec["perm"]] if spec["perm"] is not None else x


def blank_weights(spec: dict) -> dict[str, np.ndarray]:
    d, h, a = spec["obs_dim"], spec["hidden"], spec["n_actions"]
    return {"L1": np.zeros((h, d)), "B1": np.zeros(h), "L2": np.zeros((h, h)), "B2": np.zeros(h),
            "L3": np.zeros((a, h)), "B3": np.zeros(a)}


def play(spec: dict, weights: dict[str, np.ndarray], episodes: int, seed: int) -> list[float]:
    """Mean-return rollouts with actions sampled from softmax(logits), as in Experiment 5."""
    rng = np.random.default_rng(seed)
    env = make_env(spec)
    returns = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total, done = 0.0, False
        while not done:
            x = encode(spec, env, obs)
            h1 = np.tanh(weights["L1"] @ x + weights["B1"])
            h2 = np.tanh(weights["L2"] @ h1 + weights["B2"])
            logits = weights["L3"] @ h2 + weights["B3"]
            p = np.exp(logits - logits.max())
            action = int(rng.choice(len(p), p=p / p.sum()))
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns


def add_baseline(spec: dict, episodes: int = 32) -> dict:
    """low = mean return of the blank (zero-weight, uniformly random) network."""
    spec["low"] = float(np.mean(play(spec, blank_weights(spec), episodes, seed=10**6)))
    return spec


# ----------------------------------------------------------------------------- the weight DSL
_INDEX = r"(\d+:\d+|\d+|\{[\d,]*\})"
_NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
_MATRIX_LINE = re.compile(rf"^(L[123])\[{_INDEX},{_INDEX}\]={_NUMBER}$")
_BIAS_LINE = re.compile(rf"^(B[123])\[{_INDEX}\]={_NUMBER}$")
_BLOCK = re.compile(r"<weights>(.*?)(</weights>|$)", re.S)


def _indices(token: str, size: int) -> list[int] | None:
    if token.startswith("{"):
        items = [int(t) for t in token[1:-1].split(",") if t]
    elif ":" in token:
        lo, hi = (int(t) for t in token.split(":"))
        items = list(range(lo, hi))
    else:
        items = [int(token)]
    return items if items and all(0 <= i < size for i in items) else None


def parse_program(text: str, spec: dict) -> tuple[dict[str, np.ndarray] | None, dict]:
    """Program text -> weights of the blank network (no code is executed)."""
    blocks = _BLOCK.findall(text)
    if not blocks:
        return None, {"has_block": False, "closed": False, "valid_lines": 0, "invalid_lines": 0, "nonzero": 0}
    body, closing = blocks[-1]
    weights = blank_weights(spec)
    valid = invalid = 0
    for raw in body.splitlines():
        line = re.sub(r"\s+", "", raw)
        if not line:
            continue
        matrix, bias = _MATRIX_LINE.match(line), _BIAS_LINE.match(line)
        ok = False
        if matrix or bias:
            name = (matrix or bias).group(1)
            value = float((matrix or bias).groups()[-1])
            target = weights[name]
            if math.isfinite(value) and abs(value) <= MAX_ABS_WEIGHT:
                if matrix:
                    rows, cols = _indices(matrix.group(2), target.shape[0]), _indices(matrix.group(3), target.shape[1])
                    if rows is not None and cols is not None:
                        target[np.ix_(rows, cols)] = value
                        ok = True
                else:
                    rows = _indices(bias.group(2), target.shape[0])
                    if rows is not None:
                        target[rows] = value
                        ok = True
        valid += ok
        invalid += not ok
    nonzero = int(sum((w != 0).sum() for w in weights.values()))
    return weights, {"has_block": True, "closed": bool(closing), "valid_lines": valid, "invalid_lines": invalid,
                     "nonzero": nonzero}


def program_from_weights(weights: dict[str, np.ndarray]) -> str:
    """Inverse of parse_program: one line per (row, value) group of nonzero weights."""
    lines = []
    for name in ("L1", "B1", "L2", "B2", "L3", "B3"):
        w = np.asarray(weights[name])
        if w.ndim == 1:
            for i in np.flatnonzero(w):
                lines.append(f"{name}[{i}]={w[i]:.6g}")
            continue
        for r in range(w.shape[0]):
            for value in np.unique(w[r][w[r] != 0]):
                cols = np.flatnonzero(w[r] == value)
                index = str(cols[0]) if len(cols) == 1 else "{" + ",".join(map(str, cols)) + "}"
                lines.append(f"{name}[{r},{index}]={value:.6g}")
    return "<weights>\n" + "\n".join(lines) + "\n</weights>"


# ----------------------------------------------------------------------------- reward
def score(spec: dict, text: str, episodes: int, seed: int) -> dict:
    weights, info = parse_program(text, spec)
    if weights is None:
        return {**info, "reward": FORMAT_FAILURE, "normalized": None, "mean_return": None}
    mean_return = float(np.mean(play(spec, weights, episodes, seed)))
    span = spec["high"] - spec["low"]
    normalized = float(np.clip((mean_return - spec["low"]) / span, -1.0, 1.5)) if span > 1e-9 else 0.0
    lines = info["valid_lines"] + info["invalid_lines"]
    penalty = 0.5 * info["invalid_lines"] / max(lines, 1) + (0.0 if info["closed"] else 0.1)
    return {**info, "reward": normalized - penalty, "normalized": normalized, "mean_return": mean_return}


def _score_job(job):
    return score(*job)


def score_many(specs: list[dict], texts: list[str], episodes: int, seeds: list[int], workers: int = 32) -> list[dict]:
    with ProcessPoolExecutor(min(workers, len(texts))) as pool:
        return list(pool.map(_score_job, [(s, t, episodes, seed) for s, t, seed in zip(specs, texts, seeds)]))


# ----------------------------------------------------------------------------- datasets
def build_datasets(out_dir: str = "data", n_train: int = 2048, n_eval: int = 64, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    seen: set = set()
    train = [sample_task(rng, "train", i, seen) for i in range(n_train)]
    held_out = [sample_task(rng, "eval", i, seen) for i in range(n_eval)]
    eval_specs = named_specs() + held_out
    with ProcessPoolExecutor(32) as pool:
        train = list(pool.map(add_baseline, train))
        eval_specs = list(pool.map(add_baseline, eval_specs))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, rows in (("wsp_train.jsonl", train), ("wsp_eval.jsonl", eval_specs)):
        with open(Path(out_dir) / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    families = lambda rows: {fam: sum(r["family"] == fam for r in rows) for fam in sorted({r["family"] for r in rows})}
    print(f"train {len(train)} {families(train)}; eval {len(eval_specs)} {families(eval_specs)}")


def load_tasks(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def user_prompt(spec: dict) -> str:
    return (f"{spec['text']}\n\nNetwork: D = {spec['obs_dim']} inputs, H = {spec['hidden']} hidden units, "
            f"A = {spec['n_actions']} actions.\nWrite the weight program.")


if __name__ == "__main__":
    from weight_programs import PROGRAMS

    build_datasets()
    # Check the environment: Claude's Part 3 programs, written as DSL text, must reproduce the Part 3 scores.
    named = {s["name"]: s for s in load_tasks("data/wsp_eval.jsonl") if s["name"]}
    for env_id, build in PROGRAMS.items():
        state = build()
        weights = {"L1": state["actor.0.weight"], "B1": state["actor.0.bias"], "L2": state["actor.2.weight"],
                   "B2": state["actor.2.bias"], "L3": state["actor.4.weight"], "B3": state["actor.4.bias"]}
        text = program_from_weights({k: v.double().numpy() for k, v in weights.items()})
        result = score(named[env_id], text, episodes=100, seed=0)
        print(f"{env_id:18s} lines={result['valid_lines']:4d} chars={len(text):5d} mean_return={result['mean_return']:8.2f} "
              f"low={named[env_id]['low']:8.2f} high={named[env_id]['high']:7.2f} reward={result['reward']:.3f}")
    blank = score(named["CartPole-v1"], "<weights>\n</weights>", 100, 0)
    print("blank program on CartPole: reward", round(blank["reward"], 3), "| no block:", score(named["CartPole-v1"], "hi", 10, 0)["reward"])
