import argparse
import os
import datetime
from pathlib import Path
from utils.CN import CN
import transformers
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CommonArguments:
    project_prefix: str = field(
        default_factory=lambda: str(Path(str(os.getcwd())).parent.resolve()),
        metadata={"help": "project path"}
    )
    run_type: str = field(default="collect", metadata={"help": "run_type in [collect, train, eval]"})
    collect_type: str = field(default="dagger", metadata={"help": "collect_type in [dagger]"})
    name: str = field(default='TravelLLM', metadata={"help": 'experiment name'})

    maxInput: int = field(default=500, metadata={"help": "max input instruction"})
    maxWaypoints: int = field(default=200, metadata={"help": 'max action sequence'})

    dagger_it: int = field(default=1)
    epochs: int = field(default=10)
    lr: float = field(default=0.00025, metadata={"help": "learning rate"})
    batchSize: int = field(default=1)
    trainer_gpu_device: int = field(default=0, metadata={"help": 'GPU'})

    inflection_weight_coef: float = field(default=1.9)

    dagger_mode_load_scene: List[str] = field(default_factory=list)
    dagger_update_size: int = field(default=8000)
    dagger_mode: str = field(default="end", metadata={"help": 'dagger mode in [end middle nearest]'})
    dagger_p: float = field(default=0.4, metadata={"help": 'dagger p'})

    tokenizer_use_bert: bool = field(default=True)

    simulator_tool_port: int = field(default=30000, metadata={"help": "simulator_tool port"})
    DDP_MASTER_PORT: int = field(default=80002, metadata={"help": "DDP MASTER_PORT"})

    continue_start_from_dagger_it: Optional[int] = field(default=None)
    continue_start_from_checkpoint_path: Optional[str] = field(default=None)

    vlnbert: bool = field(default=False)
    featdropout: float = field(default=0.4)
    action_feature: int = field(default=32)
    
    eval_save_path: Optional[str] = field(default=None)
    dagger_save_path: Optional[str] = field(default='$/media/ubuntu/data/lcx/traveluav/uav_navigation-main/data/dagger_data')
    activate_maps: Optional[List[str]] = field(default_factory=list)

    gpu_id: int = field(default=4, metadata={"help": "simulator gpus"})
    always_help: bool = field(default=False)
    use_gt: bool = field(default=False)

    dataset_path: Optional[str] = field(default='/media/ubuntu/data/lcx/dataset/traveluav_dataset')
    eval_json_path: Optional[str] = field(default=None)
    train_json_path: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/uav_navigation-main/output_728.json')
    object_name_json_path: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/meta/object_description.json')
    map_spawn_area_json_path: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/TravelUAV/TravelUAV_data_json/data/meta/map_spawnarea_info.json')
    
@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_grid_pinpoints: Optional[str] = field(default=None)
    input_prompt: Optional[str] = field(default=None)
    refine_prompt: Optional[bool] = field(default=True)
    mm_use_im_start_end: bool = field(default=False)

    
@dataclass
class ModelArguments:
    model_path: Optional[str] = field(default="/media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32_result")
    model_base: Optional[str] = field(default='/media/ubuntu/data/lcx/model/traveluav_model_zoo/vicuna-7b-v1.5')
    traj_model_path: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/work_dirs/train_traj_model_bs128_drop0.1_lr_5e-4')
    vision_tower: Optional[str] = field(default='/media/ubuntu/data/lcx/model/traveluav_model_zoo/LAVIS/eva_vit_g.pth')
    image_processor: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/llamavid/processor/clip-patch14-224')
    groundingdino_config: Optional[str] = field(default='/media/ubuntu/data/lcx/traveluav/uav_navigation-main/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py')
    groundingdino_model_path: Optional[str] = field(default='/media/ubuntu/data/lcx/model/traveluav_model_zoo/groundingdino/groundingdino_swint_ogc.pth')
    
    
parser = transformers.HfArgumentParser((CommonArguments, ModelArguments, DataArguments))
args, model_args, data_args = parser.parse_args_into_dataclasses()

args.make_dir_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
args.logger_file_name = '{}/workdir/{}/logs/{}_{}.log'.format(args.project_prefix, args.run_type, args.collect_type, args.make_dir_time)


# args.run_type = 'collect'
assert args.run_type in ['collect', 'train', 'eval'], 'run_type error'
# args.collect_type = 'TF'
assert args.collect_type in ['TF', 'dagger'], 'collect_type error'


args.machines_info = [
    {
        'MACHINE_IP': '127.0.0.1',
        'SOCKET_PORT': int(args.simulator_tool_port),
        'MAX_SCENE_NUM': 16,
        'open_scenes': [],
    },
]


args.TRAIN_VOCAB = Path(args.project_prefix) / 'DATA/data/aerialvln/train_vocab.txt'
args.TRAINVAL_VOCAB = Path(args.project_prefix) / 'DATA/data/aerialvln/train_vocab.txt'
args.vocab_size = 10038


default_config = CN.clone()
default_config.make_dir_time = args.make_dir_time
default_config.freeze()

