#!/bin/bash

GPU_ID=${GPU_ID:-0}
MODEL="resnet1d"
DATASET="ptbxl"
TASK="cls_6class"
BATCH_SIZE=${BATCH_SIZE:-512}

echo ">>> Start Training: $DATASET - $TASK ($MODEL)"

python main.py \
    task=$TASK \
    dataset=$DATASET \
    model=$MODEL \
    training.gpu=$GPU_ID \
    training.batch_size=$BATCH_SIZE \
    training.epochs=100

echo ">>> Done: $DATASET"
