#!/bin/bash
# WaveletDiff on the seven thesis datasets, seeds 1 and 2, evaluated with the thesis pipeline (src/evaluation).
# Run from the repository root.
SEEDS=${SEEDS:-"1 2"}
LEN=${LEN:-24}

cd src
for seed in $SEEDS; do
  for name in etth1 etth2 stocks exchange_rate eeg energy mujoco; do
    exp=wd_${name}_${LEN}_seed${seed}
    echo "=== $name  T=$LEN  seed=$seed"
    # train.py samples 10000 windows after training and writes real_samples.npy / generated_samples.npy / config.yaml
    python train.py --experiment_name $exp --dataset $name --seq_len $LEN --seed $seed --num_samples 10000
    python evaluation/evaluate.py --experiment_name $exp | tee ../outputs/$exp/evaluation.txt
  done
done
