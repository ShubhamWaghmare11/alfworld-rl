# bash scripts/run_sft_obs.sh [weight]
# SFT on the same data as sft_r0_k10, plus a loss on predicting the current observation (default weight 0.5),
# then eval on valid_unseen with a 10-step history. Everything else as in the sft_r0_k10 run.
set -eo pipefail
W=${1:-0.5}
NAME=sft_obs$(echo $W | tr -d .)
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
[ -d $ALFWORLD_DATA/json_2.1.1 ] || alfworld-download
mkdir -p data /workspace/results
[ -f data/sft_r0_k10.jsonl ] || python -c "from huggingface_hub import hf_hub_download as h; h('Shubhamw11/alfworld-rl-data', 'sft_r0_k10.jsonl', repo_type='dataset', local_dir='data')"

python -m src.sft --data data/sft_r0_k10.jsonl --obs_weight $W --check
python -u -m src.sft --data data/sft_r0_k10.jsonl --max_len 2048 --obs_weight $W --out /workspace/checkpoints/$NAME \
    --hf_repo Shubhamw11/alfworld-qwen1.5b-${NAME//_/-} --run_name $NAME --wandb 2>&1 | tee /workspace/$NAME.log

python -u -m src.eval --model /workspace/checkpoints/$NAME/epoch2 --history_k 10 --run_name ${NAME}_0shot \
    --out_dir /workspace/results --wandb 2>&1 | tee /workspace/${NAME}_eval.log

NAME=$NAME python - <<'PY'
import os
from huggingface_hub import HfApi
n = os.environ["NAME"]
api = HfApi()
for local, remote in [(f"/workspace/results/{n}_0shot.json", f"results/{n}_0shot.json"),
                      (f"/workspace/{n}.log", f"logs/{n}.log"), (f"/workspace/{n}_eval.log", f"logs/{n}_eval.log")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
    print("up", remote)
PY
echo ALL DONE
