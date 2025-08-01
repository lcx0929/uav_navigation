#!/bin/bash
# change the root_dir and dataset_path to your own path

root_dir=/media/ubuntu/data/lcx/traveluav/uav_navigation-main # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
CUDA_VISIBLE_DEVICES=2 python -m llamavid.train.train_traj_model \
    --model_name_or_path /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth \
    --vision_tower /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --output_dir $model_dir/work_dirs/train_traj_model_ours \
    --data_path /media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/traj_train/train_balance.json \
    --dataset_path /media/lcx/sia-vision/drone/TravelUAV/traveluav/dataset/ \
    --val_data_path /media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/traj_train/val_8s_8k.json \
    --learning_rate 5e-5 \
    --drop_rate 0.1 \
    --bs 128 \
    --epoch 6 \
    --bf16 True \
    --denosing True \