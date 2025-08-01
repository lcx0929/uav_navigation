#!/bin/bash

# ROOT_DIR='/path/to/your/root/eval/result/dir' # ROOT_DIR="./closeloop_eval/"
# ANALYSIS_LIST="eval dir list" # ANALYSIS_LIST="baseline baseline2"
# PATH_TYPE_LIST="full easy hard" # full easy hard

ROOT_DIR='/media/ubuntu/data/lcx/traveluav/uav_navigation-main/eval_results/baseline_0.05dataset'
ANALYSIS_LIST="/media/ubuntu/data/lcx/traveluav/uav_navigation-main/eval_results/baseline_0.05dataset"
PATH_TYPE_LIST="full easy hard"

CUDA_VISIBLE_DEVICES=4 python3 /media/ubuntu/data/lcx/traveluav/uav_navigation-main/utils/metric.py \
    --root_dir $ROOT_DIR \
    --analysis_list $ANALYSIS_LIST \
    --path_type_list $PATH_TYPE_LIST
