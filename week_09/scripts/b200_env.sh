# Source before running vLLM, training or evaluation on the B200 node.
export HF_HOME=$HOME/hf HF_HUB_OFFLINE=1
export VLLM_USE_V1=1                                          # as set by agentflow/scripts/restart_ray.sh
export JUDGE_BASE_URL=http://localhost:8000/v1                # local judge instead of gpt-4o
export WIKI_RETRIEVER_URL=http://127.0.0.1:8002/retrieve      # local wiki-18 search instead of Google/Wikipedia APIs
