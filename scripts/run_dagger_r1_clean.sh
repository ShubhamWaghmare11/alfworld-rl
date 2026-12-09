set -eo pipefail
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export ALFWORLD_DATA=/workspace/alfworld_data
export HF_HOME=/workspace/hf
mkdir -p data /workspace/results

python - <<'EOF'
from huggingface_hub import hf_hub_download
for f in ["sft_r0_k10.jsonl", "dagger_r1.jsonl", "rationales_dagger_r1.jsonl"]:
    hf_hub_download("Shubhamw11/alfworld-rl-data", f, repo_type="dataset", local_dir="data")
EOF

python scripts/clean_dagger.py data/dagger_r1.jsonl data/dagger_r1_clean.jsonl 2>&1 | tee /workspace/dagger_r1_clean.log
python -u -m src.sft_data --expert data/dagger_r1_clean.jsonl --rationales data/rationales_dagger_r1.jsonl \
    --out data/sft_dagger_r1_clean.jsonl --history_k 10 2>&1 | tee -a /workspace/dagger_r1_clean.log
cat data/sft_r0_k10.jsonl data/sft_dagger_r1_clean.jsonl > data/sft_r1b.jsonl
wc -l data/sft_r0_k10.jsonl data/sft_dagger_r1_clean.jsonl data/sft_r1b.jsonl | tee -a /workspace/dagger_r1_clean.log

python -u -m src.sft --data data/sft_r1b.jsonl --max_len 2048 --out /workspace/checkpoints/sft_r1b \
    --hf_repo Shubhamw11/alfworld-qwen1.5b-sft-r1b --run_name sft_r1b --wandb 2>&1 | tee /workspace/sft_r1b.log

python -u -m src.eval --model /workspace/checkpoints/sft_r1b/epoch2 --history_k 10 --run_name sft_r1b_0shot \
    --out_dir /workspace/results --wandb 2>&1 | tee /workspace/sft_r1b_eval.log

python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi()
R = "Shubhamw11/alfworld-rl-data"
for local, remote in [("data/dagger_r1_clean.jsonl", "dagger_r1_clean.jsonl"),
                      ("data/sft_dagger_r1_clean.jsonl", "sft_dagger_r1_clean.jsonl"),
                      ("data/sft_dagger_r1_clean_stats.json", "sft_dagger_r1_clean_stats.json"),
                      ("/workspace/results/sft_r1b_0shot.json", "results/sft_r1b_0shot.json"),
                      ("/workspace/dagger_r1_clean.log", "logs/dagger_r1_clean.log"),
                      ("/workspace/sft_r1b.log", "logs/sft_r1b.log"),
                      ("/workspace/sft_r1b_eval.log", "logs/sft_r1b_eval.log")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=R, repo_type="dataset")
    print("up", remote)
EOF
echo ALL DONE
