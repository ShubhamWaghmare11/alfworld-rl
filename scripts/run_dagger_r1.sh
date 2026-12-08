set -eo pipefail
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
R=Shubhamw11/alfworld-rl-data
mkdir -p data /workspace/results

python - <<'EOF'
from huggingface_hub import hf_hub_download, snapshot_download
hf_hub_download("Shubhamw11/alfworld-rl-data", "sft_r0_k10.jsonl", repo_type="dataset", local_dir="data")
snapshot_download("Shubhamw11/alfworld-qwen1.5b-sft-r0-k10", allow_patterns=["epoch2/*"],
                  local_dir="/workspace/checkpoints/sft_r0_k10")
EOF

python -u -m src.dagger --model /workspace/checkpoints/sft_r0_k10/epoch2 --out data/dagger_r1.jsonl \
    --n_games 500 --batch_size 32 --history_k 10 2>&1 | tee /workspace/dagger_r1.log

python -u -m src.rationales --inp data/dagger_r1.jsonl --out data/rationales_dagger_r1.jsonl \
    --hf_repo $R --wandb 2>&1 | tee -a /workspace/dagger_r1.log

python -u -m src.sft_data --expert data/dagger_r1.jsonl --rationales data/rationales_dagger_r1.jsonl \
    --out data/sft_dagger_r1.jsonl --history_k 10 2>&1 | tee -a /workspace/dagger_r1.log
cat data/sft_r0_k10.jsonl data/sft_dagger_r1.jsonl > data/sft_r1.jsonl
wc -l data/sft_r0_k10.jsonl data/sft_dagger_r1.jsonl data/sft_r1.jsonl

python -u -m src.sft --data data/sft_r1.jsonl --max_len 2048 --out /workspace/checkpoints/sft_r1 \
    --hf_repo Shubhamw11/alfworld-qwen1.5b-sft-r1 --run_name sft_r1 --wandb 2>&1 | tee /workspace/sft_r1.log

python -u -m src.eval --model /workspace/checkpoints/sft_r1/epoch2 --history_k 10 --run_name sft_r1_0shot \
    --out_dir /workspace/results --wandb 2>&1 | tee /workspace/sft_r1_eval.log

python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi()
R = "Shubhamw11/alfworld-rl-data"
for local, remote in [("data/dagger_r1.jsonl", "dagger_r1.jsonl"),
                      ("data/sft_dagger_r1.jsonl", "sft_dagger_r1.jsonl"),
                      ("data/sft_dagger_r1_stats.json", "sft_dagger_r1_stats.json"),
                      ("/workspace/results/sft_r1_0shot.json", "results/sft_r1_0shot.json"),
                      ("/workspace/dagger_r1.log", "logs/dagger_r1.log"),
                      ("/workspace/sft_r1.log", "logs/sft_r1.log"),
                      ("/workspace/sft_r1_eval.log", "logs/sft_r1_eval.log")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=R, repo_type="dataset")
    print("up", remote)
EOF
echo ALL DONE
