#!/bin/bash
# change the dataset_path to your own path

root_dir=. # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
sim_dir=/media/ubuntu/data/lcx

CUDA_VISIBLE_DEVICES=3 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 0 \
    --simulator_tool_port 50000 \
    --DDP_MASTER_PORT 80018 \
    --batchSize 1 \
    --always_help True \
    --use_gt True \
    --maxWaypoints 200 \
    --dataset_path /media/ubuntu/data/lcx/dataset/traveluav_dataset \
    --eval_save_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/eval_results/ours_0.05dataset_with_diffusion \
    --model_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/ours_0.05dataset \
    --model_base /media/ubuntu/data/lcx/model/traveluav_model_zoo/vicuna-7b-v1.5 \
    --vision_tower /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/llamavid/processor/clip-patch14-224 \
    --traj_model_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/train_traj_model_baseline_0.05dataset \
    --eval_json_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/data/meta/map_spawnarea_info.json \
    --object_name_json_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/data/meta/object_description.json \
    --groundingdino_config /media/ubuntu/data/lcx/traveluav/uav_navigation-main/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth