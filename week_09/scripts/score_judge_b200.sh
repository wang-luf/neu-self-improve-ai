#!/usr/bin/env bash
# Usage: score.sh LABEL  -> judge-score test/webinstruct/results/LABEL with the dedicated judge server (GPU 6, port 8011)
cd ~/repo/week_09/agentflow/test && source ../.venv/bin/activate && source ~/b200_env.sh
export JUDGE_BASE_URL=http://localhost:8011/v1
python calculate_score_unified.py --task_name webinstruct --data_file webinstruct/data/data.json \
  --result_dir webinstruct/results/$1 --response_type direct_output --output_file final_scores_direct_output.json
echo "JUDGE_FAILURES=$(grep -c JUDGE_FAILURE ~/logs/score_$1.log)"
