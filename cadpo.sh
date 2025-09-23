#!/bin/bash
# -----------------------------------------------------------------------------
# Author      : -
# Email       : -
# Date        : 2025-09-23
# Description : Script to train/inference
# License     : -
# -----------------------------------------------------------------------------

CUDA_VISIBLE_DEVICES=0,1 accelerate launch --config_file recipes/accelerate_configs/zero2.yaml src/open_r1/cadpo.py \
    --config recipes/CP_001/dpo/cadpo_config.yaml #zero2    
#lora merge save    
python src/open_r1/model_save.py --config recipes/CP_001/dpo/cadpo_config.yaml

CUDA_VISIBLE_DEVICES=0,1 python inference.py
