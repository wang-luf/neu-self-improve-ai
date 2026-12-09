#!/usr/bin/env bash
# Part 2 final step, run unattended: wait for the Flow-GRPO run to finish, export its LoRA adapter,
# then evaluate the Part 2 planner on the 1,000-question WebInstruct test split with three identical
# server pairs (planner + fixed modules) in parallel, and score it with both scorers.
set -x
cd ~/repo/week_09/agentflow && source .venv/bin/activate && source ~/b200_env.sh
P1=~/repo/week_09/results/flowgrpo-step25/lora_adapter
P2DIR=~/repo/week_09/part2/flowgrpo-webinstruct-step25
until grep -q "^EXIT=" ~/logs/p2_trainer.log; do sleep 60; done
date -u +"training finished %FT%TZ"

# 1. export the final adapter (verl.model_merger writes lora_alpha=0; keep the training-time config)
CKPT=$(ls -d checkpoints/week9-agentflow/week9-part2-webinstruct-lora/global_step_* | sort -V | tail -1)/actor
echo "exporting $CKPT"
python -m verl.model_merger merge --backend fsdp --local_dir "$CKPT" --target_dir "$P2DIR" --use_cpu_initialization > ~/logs/p2_export.log 2>&1
cp "$CKPT/lora_adapter/adapter_config.json" "$P2DIR/lora_adapter/adapter_config.json"
find "$P2DIR" -maxdepth 1 -type f -delete
ls -la "$P2DIR/lora_adapter"

# 2. free the training GPUs
tmux kill-session -t watchdog; tmux kill-session -t p2-rollout; tmux kill-session -t p2-trainer
tmux kill-session -t qwen; tmux kill-session -t verifier; tmux kill-session -t eval-planner
sleep 20
for pid in $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | awk -F", " '/ray::/ {print $1}'); do kill "$pid"; done
sleep 10; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 3. three identical planner servers (both adapters) and two extra fixed-module servers
LORA="--enable-lora --max-lora-rank 16 --lora-modules week9-part1=$P1 week9-part2=$P2DIR/lora_adapter"
tmux new -d -s planner-a "CUDA_VISIBLE_DEVICES=2 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8001 $LORA >> ~/logs/eval_planner.log 2>&1"
tmux new -d -s planner-b "CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8003 $LORA >> ~/logs/eval_planner_b.log 2>&1"
tmux new -d -s planner-c "CUDA_VISIBLE_DEVICES=7 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8004 $LORA >> ~/logs/eval_planner_c.log 2>&1"
tmux new -d -s fixed-b "CUDA_VISIBLE_DEVICES=5 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8012 --enable-lora --max-lora-rank 16 >> ~/logs/eval_fixed_b.log 2>&1"
tmux new -d -s fixed-c "CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct --host :: --port 8013 --enable-lora --max-lora-rank 16 >> ~/logs/eval_fixed_c.log 2>&1"
for port in 8001 8003 8004 8010 8012 8013; do
  until bash ~/b200_health.sh $port | grep -q "qwen:$port=\[OK\]"; do sleep 10; done
done
for port in 8001 8003 8004; do curl -s localhost:$port/v1/models | python -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"; done

# 4. evaluate the Part 2 planner in three slices
date -u +"part2 eval start %FT%TZ"
run_slice() {  # planner_port fixed_port start end
  VLLM_BASE_URL=http://localhost:$2/v1 JUDGE_BASE_URL=http://localhost:8011/v1 TASK=webinstruct \
  LABEL=AgentFlow-part2-step25 MODEL_NAME=week9-part2 BASE_URL=http://localhost:$1/v1 PARALLEL=16 \
  START=$3 END=$4 SKIP_SCORING=1 bash test/bamboogle/run_assignment.sh > ~/logs/p2_eval_part2_$3.log 2>&1
}
run_slice 8001 8010 0 334 & run_slice 8003 8012 334 667 & run_slice 8004 8013 667 1000 &
wait
date -u +"part2 eval end %FT%TZ"
ls test/webinstruct/results/AgentFlow-part2-step25 | grep -c output_

# 5. score: local judge (port 8011) and general-verifier (restarted on GPU 7)
bash ~/score.sh AgentFlow-part2-step25 > ~/logs/score_AgentFlow-part2-step25.log 2>&1
grep -o -E "Accuracy: [0-9.]+% \([0-9/]+\)|JUDGE_FAILURES=[0-9]+" ~/logs/score_AgentFlow-part2-step25.log
tmux kill-session -t planner-c; sleep 15
tmux new -d -s verifier "CUDA_VISIBLE_DEVICES=7 vllm serve TIGER-Lab/general-verifier --host :: --port 8020 >> ~/logs/verifier.log 2>&1"
until curl -s -o /dev/null localhost:8020/v1/models; do sleep 10; done
(cd test && python score_general_verifier.py webinstruct/data/data.json webinstruct/results/AgentFlow-part2-step25)
date -u +"ALL DONE %FT%TZ"
