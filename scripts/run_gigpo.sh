# bash scripts/run_gigpo.sh smoke          2 iterations, checks the vllm weight swap and measures time per iteration
# bash scripts/run_gigpo.sh gigpo 100      main run, then eval on valid_unseen
# bash scripts/run_gigpo.sh grpo 100       same, without the step advantage
# bash scripts/run_gigpo.sh gigpo_g1 150   gigpo with gamma=1 (no preference for shorter wins)
# bash scripts/run_gigpo.sh grpo 150 1     another seed, saved as grpo_s1 (seed 0 keeps the plain names)
# re-running the same command after a crash resumes from the last saved iteration
set -eo pipefail
MODE=${1:-smoke}
ITERS=${2:-100}
SEED=${3:-0}
NAME=$MODE
[ "$SEED" != 0 ] && NAME=${MODE}_s${SEED}
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
mkdir -p /workspace/results
BASE=/workspace/checkpoints/sft_r0_k10/epoch2
[ -d $BASE ] || python -c "from huggingface_hub import snapshot_download as s; s('Shubhamw11/alfworld-qwen1.5b-sft-r0-k10', allow_patterns=['epoch2/*'], local_dir='/workspace/checkpoints/sft_r0_k10')"

if [ "$MODE" = smoke ]; then
    python -u -m src.gigpo --model $BASE --out /workspace/gigpo_smoke --iters 2 --save_every 1000 --check_sync 2>&1 | tee /workspace/gigpo_smoke.log
    exit 0
fi

W=1.0; G=0.95
[ "$MODE" = grpo ] && W=0
[ "$MODE" = gigpo_g1 ] && G=1.0
python -u -m src.gigpo --model $BASE --out /workspace/checkpoints/$NAME --step_weight $W --gamma $G --iters $ITERS --seed $SEED \
    --hf_repo Shubhamw11/alfworld-qwen1.5b-$NAME --run_name $NAME --wandb --check_sync 2>&1 | tee -a /workspace/$NAME.log

CKPT=/workspace/checkpoints/$NAME/iter_$(printf %04d $ITERS)
python -u -m src.eval --model $CKPT --history_k 10 --run_name ${NAME}_0shot --out_dir /workspace/results --wandb 2>&1 | tee /workspace/${NAME}_eval.log

NAME=$NAME python - <<'PY'
import os
from huggingface_hub import HfApi
m = os.environ["NAME"]
api = HfApi()
for local, remote in [(f"/workspace/results/{m}_0shot.json", f"results/{m}_0shot.json"),
                      (f"/workspace/{m}.log", f"logs/{m}.log"), (f"/workspace/{m}_eval.log", f"logs/{m}_eval.log")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
    print("up", remote)
PY
echo ALL DONE
