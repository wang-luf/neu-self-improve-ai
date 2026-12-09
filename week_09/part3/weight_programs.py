"""Weight-space programs for the five Week 5/7 environments (Part 3, deliverable 1).

Claude plays the role of GPT-6 Astra in Experiment 5 of "Sparks of Weight-Space
Programming": it writes the weights of a blank policy network directly, with
no training, no gradients and no environment rollouts. The network has exactly
the shape of the Week 7 PPO actor (obs -> 64 -> 64 -> actions, tanh) and reads
the same encoded observations (`encode_observation` in week_07/ppo.py).

Each environment gets a short program, written from the environment's rules and
source code, and the program is translated into weights:

- CliffWalking-v1: up from the start, right along row 2, down into the goal.
- Taxi-v4: drive to the passenger and pick up, then drive to the destination and
  drop off. Driving rule: move horizontally toward the target column unless a
  wall blocks it, otherwise move toward row 2 (which has no walls); once in the
  target column, move vertically.
- CartPole-v1: push right iff theta + 0.16 theta_dot + 0.053 x + 0.085 x_dot > 0
  (bang-bang version of an LQR law derived from the linearised source dynamics).
- MountainCar-v0: push in the direction of the velocity (left when at rest).
- Acrobot-v1: apply torque with the sign of theta2_dot; the energy identity
  dE/dt = torque * theta2_dot makes every step add energy.
- FrozenLake8x8-v1 (sixth environment): one-step look-ahead over the three
  slip outcomes, avoiding holes, toward the goal (no value iteration).

Table policies (one-hot inputs) are expanded state by state from the program
by `table_network`; this only enumerates states, it does not run the
environment or search over weights. The weights are written once and scored
once by `evaluate.py`.
"""

from __future__ import annotations

import math

import numpy as np
import torch

HIDDEN = 64
LOGIT = 20.0  # chosen action logit; others 0 -> probability > 1 - 1e-7


def blank_actor(obs_dim: int, n_actions: int) -> dict[str, torch.Tensor]:
    """Zero weights with the Week 7 actor layout (Sequential indices 0, 2, 4)."""
    return {
        "actor.0.weight": torch.zeros(HIDDEN, obs_dim), "actor.0.bias": torch.zeros(HIDDEN),
        "actor.2.weight": torch.zeros(HIDDEN, HIDDEN), "actor.2.bias": torch.zeros(HIDDEN),
        "actor.4.weight": torch.zeros(n_actions, HIDDEN), "actor.4.bias": torch.zeros(n_actions),
    }


def table_network(actions: list[int], n_actions: int) -> dict[str, torch.Tensor]:
    """One-hot state -> hidden unit of its action -> pass-through -> large logit."""
    w = blank_actor(len(actions), n_actions)
    for state, action in enumerate(actions):
        w["actor.0.weight"][action, state] = 3.0           # h1[a] = tanh(3) for the chosen action
    for a in range(n_actions):
        w["actor.2.weight"][a, a] = 3.0                     # h2[a] = tanh(3 * h1[a])
        w["actor.4.weight"][a, a] = LOGIT / math.tanh(3 * math.tanh(3))
    return w


def sign_network(obs_dim: int, n_actions: int, direction: list[float], gain: float,
                 positive_action: int, negative_action: int, rest_action: int | None = None) -> dict[str, torch.Tensor]:
    """h = tanh(gain * direction . obs); pick positive_action if h > 0 else negative_action."""
    w = blank_actor(obs_dim, n_actions)
    w["actor.0.weight"][0] = gain * torch.tensor(direction)
    w["actor.2.weight"][0, 0] = 3.0
    scale = LOGIT / math.tanh(3.0)
    w["actor.4.weight"][positive_action, 0] = scale
    w["actor.4.weight"][negative_action, 0] = -scale
    for a in range(n_actions):
        if a not in (positive_action, negative_action):
            w["actor.4.bias"][a] = -LOGIT                     # never pick the remaining actions
    if rest_action is not None:
        w["actor.4.bias"][rest_action] += 2.0                 # tie-break when h == 0 exactly
    return w


# ---------------------------------------------------------------- CliffWalking
def cliffwalking_actions() -> list[int]:
    up, right, down = 0, 1, 2
    actions = []
    for state in range(48):
        row, col = divmod(state, 12)
        if row < 2:
            actions.append(down)                              # come down to the safe corridor
        elif row == 2:
            actions.append(down if col == 11 else right)      # corridor, then drop into the goal
        else:
            actions.append(up)                                # start square (cliff/goal are never acted in)
    return actions


# ---------------------------------------------------------------- Taxi
TAXI_MAP = [
    "+---------+",
    "|R: | : :G|",
    "| : | : : |",
    "| : : : : |",
    "| | : | : |",
    "|Y| : |B: |",
    "+---------+",
]
TAXI_LOCS = [(0, 0), (0, 4), (4, 0), (4, 3)]
SOUTH, NORTH, EAST, WEST, PICKUP, DROPOFF = range(6)


def taxi_drive(row: int, col: int, target: tuple[int, int]) -> int:
    t_row, t_col = target
    if col != t_col:
        if t_col > col and TAXI_MAP[1 + row][2 * col + 2] == ":":
            return EAST
        if t_col < col and TAXI_MAP[1 + row][2 * col] == ":":
            return WEST
        return SOUTH if row < 2 else NORTH                   # blocked: row 2 has no walls
    return SOUTH if row < t_row else NORTH


def taxi_actions() -> list[int]:
    actions = []
    for state in range(500):
        dest = state % 4
        passenger = (state // 4) % 5
        col = (state // 20) % 5
        row = state // 100
        if passenger == 4:                                    # passenger in the taxi
            target, finish = TAXI_LOCS[dest], DROPOFF
        else:
            target, finish = TAXI_LOCS[passenger], PICKUP
        actions.append(finish if (row, col) == target else taxi_drive(row, col, target))
    return actions


# ---------------------------------------------------------------- continuous tasks
def cartpole_network() -> dict[str, torch.Tensor]:
    # inputs are x/4.8, x_dot/5, theta/0.42, theta_dot/5; physical law: theta + 0.16 theta_dot + 0.053 x + 0.085 x_dot
    direction = [0.053 * 4.8, 0.085 * 5.0, 1.0 * 0.42, 0.16 * 5.0]
    return sign_network(4, 2, direction, gain=100.0, positive_action=1, negative_action=0)


def mountaincar_network() -> dict[str, torch.Tensor]:
    # input[1] = velocity / 0.14; push right (2) when moving right, left (0) otherwise
    return sign_network(2, 3, [0.0, 1.0], gain=1000.0, positive_action=2, negative_action=0, rest_action=0)


def acrobot_network() -> dict[str, torch.Tensor]:
    # input[5] = theta2_dot / (9 pi); torque +1 (action 2) when theta2_dot > 0, -1 (action 0) otherwise
    return sign_network(6, 3, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gain=500.0, positive_action=2, negative_action=0)


# ---------------------------------------------------------------- FrozenLake 8x8 (sixth environment)
FROZEN_MAP = ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"]
FROZEN_MOVES = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}  # LEFT, DOWN, RIGHT, UP


def frozenlake_actions() -> list[int]:
    """One-step look-ahead rule (no value iteration).

    Slipping moves the agent in the intended direction or one of the two
    perpendicular ones, never backwards. Prefer actions none of whose three
    outcomes is a hole; among them take the smallest mean Manhattan distance to
    the goal (ties: DOWN, RIGHT, LEFT, UP). Without a safe action, minimise the
    number of hole outcomes first.
    """
    def outcome(row, col, action):
        dr, dc = FROZEN_MOVES[action]
        return min(max(row + dr, 0), 7), min(max(col + dc, 0), 7)

    actions = []
    for state in range(64):
        row, col = divmod(state, 8)
        best = None
        for action in (1, 2, 0, 3):
            cells = [outcome(row, col, a) for a in (action, (action - 1) % 4, (action + 1) % 4)]
            holes = sum(FROZEN_MAP[r][c] == "H" for r, c in cells)
            distance = sum((7 - r) + (7 - c) for r, c in cells) / 3
            key = (holes, distance)
            if best is None or key < best[0]:
                best = (key, action)
        actions.append(best[1])
    return actions


PROGRAMS = {
    "CliffWalking-v1": lambda: table_network(cliffwalking_actions(), 4),
    "Taxi-v4": lambda: table_network(taxi_actions(), 6),
    "CartPole-v1": cartpole_network,
    "MountainCar-v0": mountaincar_network,
    "Acrobot-v1": acrobot_network,
    "FrozenLake8x8-v1": lambda: table_network(frozenlake_actions(), 4),
}


if __name__ == "__main__":
    from pathlib import Path

    out = Path("checkpoints/wsp")
    out.mkdir(parents=True, exist_ok=True)
    for env_id, build in PROGRAMS.items():
        weights = build()
        torch.save(weights, out / f"{env_id}.pt")
        nonzero = sum(int((v != 0).sum()) for v in weights.values())
        total = sum(v.numel() for v in weights.values())
        print(f"{env_id:16s} {nonzero:5d} nonzero of {total} actor weights")
    np.set_printoptions(linewidth=200)
    print("Taxi action table (first 40 states):", taxi_actions()[:40])
