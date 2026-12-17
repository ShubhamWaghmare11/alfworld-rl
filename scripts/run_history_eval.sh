# bash scripts/run_history_eval.sh [k]
# evaluates the SFT, GRPO and GiGPO models with a longer history window (default 50 steps)
# all three were trained with 10; tests whether the loops come from the window being too short
set -eo pipefail
K=${1:-50}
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

for pair in sft:/workspace/checkpoints/sft_r0_k10/epoch2 gigpo:/workspace/checkpoints/gigpo/iter_0150 grpo:/workspace/checkpoints/grpo/iter_0150; do
    name=${pair%%:*}; ckpt=${pair#*:}
    python -u -m src.eval --model $ckpt --history_k $K --run_name ${name}_hist${K} --out_dir /workspace/results --wandb 2>&1 | tee /workspace/${name}_hist${K}.log
    K=$K NAME=$name python - <<'PY'
import os
from huggingface_hub import HfApi
run = f"{os.environ['NAME']}_hist{os.environ['K']}"
HfApi().upload_file(path_or_fileobj=f"/workspace/results/{run}.json", path_in_repo=f"results/{run}.json",
                    repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
print("up", run)
PY
done
echo ALL DONE
