#!/usr/bin/env bash
# Restart the training fixed-module vLLM server (GPU 1, port 8000) when its engine stops answering.
# Its engine core has twice vanished without an error during training; a dead engine still answers /v1/models,
# so this probes with a real 1-token generation.
cd ~/repo/week_09/agentflow && source .venv/bin/activate && source ~/b200_env.sh
fails=0
while true; do
  if curl -s -m 30 localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"OK"}],"max_tokens":1}' | grep -q '"choices"'; then
    fails=0
  else
    fails=$((fails + 1))
  fi
  if (( fails >= 2 )); then
    echo "$(date -u +%FT%TZ) fixed server down -> restarting"
    tmux kill-session -t qwen 2>/dev/null; sleep 10
    tmux new -d -s qwen "CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8000 --enable-lora --max-lora-rank 16 >> ~/logs/qwen_fixed.log 2>&1"
    until curl -s -m 30 localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"OK"}],"max_tokens":1}' | grep -q '"choices"'; do sleep 10; done
    echo "$(date -u +%FT%TZ) fixed server back"
    fails=0
  fi
  sleep 20
done
