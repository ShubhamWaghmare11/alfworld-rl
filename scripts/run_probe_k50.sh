# bash scripts/run_probe_k50.sh
# same as run_probe.sh, but replays the SFT history-50 eval games with 50-step prompts,
# so visits more than 10 steps back are in the prompt. Hidden states only, no IFEval.
set -eo pipefail
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
[ -d $ALFWORLD_DATA/json_2.1.1 ] || alfworld-download

python - <<'PY'
from huggingface_hub import snapshot_download as s
s("Shubhamw11/alfworld-qwen1.5b-sft-r0-k10", allow_patterns=["epoch2/*"], local_dir="/workspace/checkpoints/sft_r0_k10")
s("Shubhamw11/alfworld-qwen1.5b-gigpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/gigpo")
s("Shubhamw11/alfworld-qwen1.5b-grpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/grpo")
PY

MODELS="base=Qwen/Qwen2.5-1.5B-Instruct sft=/workspace/checkpoints/sft_r0_k10/epoch2 grpo=/workspace/checkpoints/grpo/iter_0150 gigpo=/workspace/checkpoints/gigpo/iter_0150"
python -u -m src.probe_states --replay sft_hist50 --k 50 --out /workspace/probe_k50 --models $MODELS 2>&1 | tee /workspace/probe_k50.log

python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path="/workspace/probe_k50", path_in_repo="results/probe_k50", repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
api.upload_file(path_or_fileobj="/workspace/probe_k50.log", path_in_repo="logs/probe_k50.log", repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
print("uploaded")
PY
echo ALL DONE
