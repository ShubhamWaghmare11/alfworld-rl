# bash scripts/run_forgetting.sh
# general benchmarks for base, SFT, GRPO and GiGPO: did ALFWorld training cost general ability?
# MMLU (knowledge, log-likelihood), GSM8K (maths, generation), IFEval (instruction following, generation)
set -eo pipefail
cd /workspace/alfworld-rl
set -a; source /workspace/keys.env; set +a
export HF_HOME=/workspace/hf
OUT=/workspace/forgetting
mkdir -p $OUT

python - <<'PY'
from huggingface_hub import snapshot_download as s
s("Shubhamw11/alfworld-qwen1.5b-sft-r0-k10", allow_patterns=["epoch2/*"], local_dir="/workspace/checkpoints/sft_r0_k10")
s("Shubhamw11/alfworld-qwen1.5b-gigpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/gigpo")
s("Shubhamw11/alfworld-qwen1.5b-grpo", allow_patterns=["iter_0150/*"], local_dir="/workspace/checkpoints/grpo")
PY

ARGS="dtype=bfloat16,gpu_memory_utilization=0.8,max_model_len=4096"
for pair in base:Qwen/Qwen2.5-1.5B-Instruct sft:/workspace/checkpoints/sft_r0_k10/epoch2 grpo:/workspace/checkpoints/grpo/iter_0150 gigpo:/workspace/checkpoints/gigpo/iter_0150; do
    name=${pair%%:*}; ckpt=${pair#*:}
    lm_eval --model vllm --model_args pretrained=$ckpt,$ARGS --tasks mmlu \
        --batch_size auto --output_path $OUT/$name 2>&1 | tee $OUT/${name}_mmlu.log
    lm_eval --model vllm --model_args pretrained=$ckpt,$ARGS --tasks gsm8k,ifeval \
        --apply_chat_template --fewshot_as_multiturn \
        --batch_size auto --output_path $OUT/$name 2>&1 | tee $OUT/${name}_gen.log
done

python - <<'PY'
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="/workspace/forgetting", path_in_repo="results/forgetting",
                      repo_id="Shubhamw11/alfworld-rl-data", repo_type="dataset")
print("uploaded results/forgetting")
PY
echo ALL DONE
