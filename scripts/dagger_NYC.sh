#!/bin/bash
# change the dataset_path to your own path

root_dir=. # TravelUAV directory
model_dir=/media/ubuntu/data/lcx/model/traveluav_model_zoo

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/dagger.py \
    --run_type collect \
    --collect_type dagger \
    --name TravelLLM \
    --gpu_id 4 \
    --simulator_tool_port 30000 \
    --DDP_MASTER_PORT 80002 \
    --batchSize 1 \
    --dagger_it 1 \
    --dagger_p 0.4 \
    --maxWaypoints 200 \
    --activate_maps NYCEnvironmentMegapa \
    --dataset_path /media/ubuntu/data/lcx/dataset/traveluav_dataset \
    --dagger_save_path $root_dir/data/dagger_data \
    --model_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32_result \
    --model_base /media/ubuntu/data/lcx/model/traveluav_model_zoo/vicuna-7b-v1.5 \
    --vision_tower /media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/llamavid/processor/clip-patch14-224 \
    --traj_model_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/train_traj_model_bs128_drop0.1_lr_5e-4 \
    --train_json_path /media/ubuntu/data/lcx/traveluav/uav_navigation-main/output_728.json \
    --map_spawn_area_json_path /media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/meta/map_spawnarea_info.json \
    --object_name_json_path /media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path /media/ubuntu/data/lcx/model/traveluav_model_zoo/groundingdino/groundingdino_swint_ogc.pth


