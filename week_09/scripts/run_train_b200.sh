#!/usr/bin/env bash
# Usage: run_train_b200.sh CONFIG ROLE [VERL_OVERRIDES...]   (ROLE = rollout | trainer)
cd ~/repo/week_09/agentflow && source .venv/bin/activate && source ~/b200_env.sh
export AGENTFLOW_CONFIG=$1
role=$2; shift 2
if [[ $role == rollout ]]; then exec python train/rollout.py; else exec python train/train_agent.py "$@"; fi
