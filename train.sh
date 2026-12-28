#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/nanoGPT"
export PATH="$HOME/miniconda3/envs/fineweb50m/bin:$PATH"
export CUDA_VISIBLE_DEVICES=3,4,5,6 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_COMPILE_THREADS=4 WANDB_MODE=offline

dataset=fineweb_edu/sample-10BT-dedup/300k
out=out-fineweb-10BT-dedup-50m-300k-lr2e-2
test -s "data/$dataset/meta.pkl"
test "$(stat -Lc %s "data/$dataset/train.bin")" = 35027968328
test "$(stat -Lc %s "data/$dataset/val.bin")" = 18214992
mkdir "$out"
torchrun --standalone --nproc_per_node=4 train_300k.py config/train_fineweb_50m_300k_lr2e-2.py \
    --dataset="$dataset" --seed=1337 --out_dir="$out" \
    --wandb_run_name=10BT_dedup_300k_50m_lr2e-2 > "$out/train.log" 2>&1
