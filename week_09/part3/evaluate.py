"""Score PPO checkpoints and weight-space-programmed networks under one protocol.

Every policy is loaded into the Week 7 `ActorCritic` actor and played for
EPISODES episodes with actions sampled from its softmax (as in Experiment 5),
the Week 7 200-step cap, and reset seeds 0..EPISODES-1 shared by all policies.

Usage: python evaluate.py [--episodes 1000] [--out results/part3_scores.json] [--envs ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent / "week_07"))
from ppo import ENV_IDS, ActorCritic, encode_observation  # noqa: E402

SEEDS = [7, 17, 27]


def play(job):
    env_id, label, checkpoint, episodes = job
    torch.manual_seed(0)
    env = gym.make(env_id, max_episode_steps=200)
    obs, _ = env.reset(seed=0)
    model = ActorCritic(encode_observation(env_id, obs, env.observation_space).size, env.action_space.n)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=False)  # weight programs only define the actor
    returns, lengths, terminated_count = [], [], 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        total, steps, done = 0.0, 0, False
        while not done:
            x = torch.as_tensor(encode_observation(env_id, obs, env.observation_space))
            with torch.no_grad():
                action = Categorical(logits=model.actor(x)).sample().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
        terminated_count += int(terminated)
        returns.append(total)
        lengths.append(steps)
    env.close()
    r = np.asarray(returns)
    return {"env": env_id, "policy": label, "checkpoint": str(checkpoint), "episodes": episodes,
            "mean_return": float(r.mean()), "std_return": float(r.std()),
            "min_return": float(r.min()), "max_return": float(r.max()),
            "terminated_fraction": terminated_count / episodes, "mean_length": float(np.mean(lengths))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--envs", nargs="+", default=ENV_IDS)
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--out", default="results/part3_scores.json")
    args = parser.parse_args()

    root = Path(args.checkpoints)
    jobs = []
    for env_id in args.envs:
        for seed in SEEDS:
            jobs.append((env_id, f"PPO seed {seed}", root / "ppo" / f"{env_id}_seed{seed}.pt", args.episodes))
        jobs.append((env_id, "Weight-space program (Claude)", root / "wsp" / f"{env_id}.pt", args.episodes))
    with ProcessPoolExecutor(len(jobs)) as pool:
        results = list(pool.map(play, jobs))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    for r in results:
        print(f"{r['env']:16s} {r['policy']:32s} mean={r['mean_return']:8.2f} ± {r['std_return']:6.2f} "
              f"terminated={r['terminated_fraction']:.3f} len={r['mean_length']:.1f}")


if __name__ == "__main__":
    main()
