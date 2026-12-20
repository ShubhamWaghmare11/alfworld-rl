# bash scripts/run_probe.sh [test]
# 1. replays the SFT eval games and runs base, SFT, GRPO and GiGPO over the same prompts:
#    observation log-probs and hidden states (src/probe_states.py)
# 2. IFEval with saved responses for the same four models, to count refusals
# "test" runs only 2 games with the base model and skips IFEval, to check the code
set -eo pipefail
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
[ -d $ALFWORLD_DATA/json_2.1.1 ] || alfworld-download

if [ "$1" = test ]; then
    python -u -m src.probe_states --max_games 2 --out /workspace/probe_test --models base=Qwen/Qwen2.5-1.5B-Instruct
    exit 0
fi

python - <<'PY'
from huggingface_hub import snapshot_download as s
s("Shubhamw11/alfworld-qwen1.5b-sft-r0-k10", allow_patterns=["epoch2/*"], local_dir="/workspace/checkpoints/sft_r0_k10")
s("Shubhamw11/alfworld-qwen1.5b-gigpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/gigpo")
s("Shubhamw11/alfworld-qwen1.5b-grpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/grpo")
PY

MODELS="base=Qwen/Qwen2.5-1.5B-Instruct sft=/workspace/checkpoints/sft_r0_k10/epoch2 grpo=/workspace/checkpoints/grpo/iter_0150 gigpo=/workspace/checkpoints/gigpo/iter_0150"
python -u -m src.probe_states --out /workspace/probe --models $MODELS 2>&1 | tee /workspace/probe.log

ARGS="dtype=bfloat16,gpu_memory_utilization=0.8,max_model_len=4096"
for pair in $MODELS; do
    name=${pair%%=*}; ckpt=${pair#*=}
    lm_eval --model vllm --model_args pretrained=$ckpt,$ARGS --tasks ifeval --apply_chat_template \
        --log_samples --batch_size auto --output_path /workspace/ifeval_samples/$name 2>&1 | tail -12
done

python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path="/workspace/probe", path_in_repo="results/probe", repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
api.upload_folder(folder_path="/workspace/ifeval_samples", path_in_repo="results/ifeval_samples", repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
api.upload_file(path_or_fileobj="/workspace/probe.log", path_in_repo="logs/probe.log", repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
print("uploaded")
PY
echo ALL DONE
