#!/usr/bin/env bash

CONFIG='my_configs/voc12_aug/deeplabv3plus_r50-d8_4xb4-20k_voc12aug-512x512_freeze_dynamics.py'
GPUS=4
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29511}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
GPUS_ids="1,2,3,4"
WORK_DIR='local_results/ss/voc12_aug/deeplabv3plus_r50-d8_4xb4-20k_voc12aug-512x512_freeze_dynamics'


#PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
CUDA_VISIBLE_DEVICES=$GPUS_ids python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    tools/train.py \
    $CONFIG \
    --work-dir $WORK_DIR \
    --launcher pytorch ${@:3}
