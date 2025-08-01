#!/bin/bash
# change the root_dir and dataset_path to your own path

root_dir=/media/ubuntu/data/lcx/traveluav/uav_navigation-main # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV


deepspeed \
    --include localhost:0,1,2,3,4,5 \
    --master_port 29102 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/spilt_dataset_0.25.json \
    --dataset_path /media/ubuntu/data/lcx/dataset/traveluav_dataset \
    --output_dir $model_dir/work_dirs/ours_with_value_0.25dataset \
    --deepspeed $model_dir/scripts/zero2.json \
    --model_name_or_path /media/ubuntu/data/lcx/model/traveluav_model_zoo/vicuna-7b-v1.5/ \
    --version imgsp_uav \
    --is_multimodal True \
    --vision_tower /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --tune_waypoint_predictor True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --video_fps 1 \
    --bert_type "qformer_pretrain_freeze" \
    --num_query 32 \
    --pretrain_qformer /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/instruct_blip_vicuna7b_trimmed.pth \
    --compress_type "mean" \
    --bf16 True \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate 2e-6 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb \
    --lora_enable True \
    --method ours 