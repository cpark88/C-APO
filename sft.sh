#!/bin/bash
# -----------------------------------------------------------------------------
# Author      : -
# Email       : -
# Date        : 2025-09-23
# Description : Script to SFT
# License     : -
# -----------------------------------------------------------------------------

CUDA_VISIBLE_DEVICES=0,1 accelerate launch --config_file recipes/accelerate_configs/zero2.yaml src/open_r1/sft.py \
    --config recipes/CP_001/sft/sft_config_demo.yaml #zero2
    
python src/open_r1/model_save.py --config recipes/CP_001/sft/sft_config_demo.yaml