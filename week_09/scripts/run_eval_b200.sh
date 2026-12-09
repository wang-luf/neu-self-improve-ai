#!/usr/bin/env bash
# Usage: run_eval.sh LABEL MODEL_NAME  -> AgentFlow on test/webinstruct with the eval-only servers
cd ~/repo/week_09/agentflow && source .venv/bin/activate && source ~/b200_env.sh
export VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_BASE_URL=http://localhost:8010/v1   # eval fixed modules + judge (GPU 4)
TASK=webinstruct LABEL=$1 MODEL_NAME=$2 BASE_URL=http://localhost:8001/v1 PARALLEL=16 bash test/bamboogle/run_assignment.sh
