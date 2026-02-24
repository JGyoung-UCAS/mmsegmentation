#!/usr/bin/env bash

CONFIG='my_configs/ade/mask2former_r50_8xb2-160k_ade20k-512x512_freeze_dynamics.py'
GPUS=4
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29519}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
GPUS_ids="5,6,7,8"
WORK_DIR='local_results/ss/ADE20k/mask2former_r50_8xb2-160k_ade20k-512x512_freeze_dynamics'


#PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
CUDA_VISIBLE_DEVICES=$GPUS_ids python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    tools/train.py \
    $CONFIG \
    --resume \
    --work-dir $WORK_DIR \
    --launcher pytorch ${@:3}
