#!/usr/bin/env bash
set -x

# ======= your DEBUG / single-GPU settings =======
DEBUG=true
if [ "$DEBUG" = true ]; then
  GPUS=1
  GPUS_PER_NODE=1
  PER_DEVICE_BATCH_SIZE=1            # yours: per_device_train_batch_size=1
  shuffle_buffer_size=2
  mixture=bridge_orig
  NUM_WORKERS=0                      # yours: dataloader_num_workers=0
  TORCH_RUN_ARGS="--standalone --nnodes=1"
  save_steps=50
fi

# ======= fallbacks / computed =======
GPUS=${GPUS:-8}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NODES=$((GPUS / GPUS_PER_NODE))
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-32}
BATCH_SIZE=${BATCH_SIZE:-$((GPUS * PER_DEVICE_BATCH_SIZE))}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))  # -> 1
mixture=banana_libero_like
#mixture=${mixture:-oxe_magic_soup_plus}
NUM_WORKERS=${NUM_WORKERS:-1}
shuffle_buffer_size=${shuffle_buffer_size:-8192}

# ======= your core hyperparams =======
lr=5e-4                               # yours
epoch=5                                # yours
lora=32                                # keep (can lower to 8 for even less memory)
lora_alpha=32                          # keep (can lower to 16)
lora_target="linear+emb"

# ======= optional: spatial embedding adapt (yours) =======
ADAPT_ARGS="--adapt_emb /home/romer-vla-sim/vla/SpatialVLA/scripts/gs_spatialvla_plus.json"

# ======= logging/saving =======
save_steps=${save_steps:-10000}
cur_time=$(date "+%H-%M-%S")
date_dir=$(date "+%Y-%m-%d")

# ======= model + output (mapped from yours) =======
model_name_or_path=IPEC-COMMUNITY/spatialvla-4b-224-pt  # yours
note=$(basename $model_name_or_path)_lr${lr}_bs${PER_DEVICE_BATCH_SIZE}_node$((GPUS / GPUS_PER_NODE))_gpu${GPUS}_r${lora}_a${lora_alpha}_ep${epoch}_${lora_target}
# Set OUTPUT_DIR exactly to your target (bypass their auto dir)
OUTPUT_DIR=/home/romer-vla-sim/model_weights/fine_tuned_vla/spatialvla/banana_overfit_adapt_emb_unfreeze_vision
mkdir -p $OUTPUT_DIR

# ======= env =======
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER="pytorch"

# If you want explicit rendezvous (not required with --standalone):
# export MASTER_ADDR=127.0.0.1
# export MASTER_PORT=35075

TORCH_RUN_ARGS=${TORCH_RUN_ARGS:-"--nnodes $NODES --nproc-per-node $GPUS_PER_NODE --master_addr $MASTER_ADDR --master_port $MASTER_PORT"}

# keep a copy of launch script
cp $(realpath "$0") ${OUTPUT_DIR}

# ======= launch =======
torchrun $TORCH_RUN_ARGS \
  train/spatialvla_finetune.py \
  --model_name_or_path ${model_name_or_path} \
  ${ADAPT_ARGS} \
  --lora ${lora} \
  --lora_alpha ${lora_alpha} \
  --lora_target ${lora_target} \
  --ignore_data_skip True \
  --data_root_dir /home/romer-vla-sim/tensorflow_datasets/ \
  --data_mix ${mixture} \
  --shuffle_buffer_size ${shuffle_buffer_size} \
  --obs_backward_steps 0 \
  --obs_backward_delta 1 \
  --action_forward_steps 3 \
  --flash_attn True \
  --output_dir ${OUTPUT_DIR} \
  --overwrite_output_dir False \
  --freeze_vision_tower False \
  --dataloader_num_workers ${NUM_WORKERS} \
  --bf16 True \
  --tf32 True \
  --num_train_epochs ${epoch} \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --save_strategy steps \
  --save_steps ${save_steps} \
  --save_total_limit 3 \
  --learning_rate ${lr} \
  --weight_decay 0.0 \
  --warmup_ratio 0.005 \
  --lr_scheduler_type linear \
  --logging_steps 100 \
  --do_train True \
  --grad_checkpoint True \
  --deepspeed scripts/zero1.json \
  --report_to tensorboard \
  --log_level warning \
#  --freeze_vision_tower True

