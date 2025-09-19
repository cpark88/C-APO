CUDA_VISIBLE_DEVICES=0,1 python cot_generation_vllm.py --domain='Office_Products' --num_gpus=2

CUDA_VISIBLE_DEVICES=0,1 python negative_cot_generation_vllm.py --domain='Office_Products' --num_gpus=2 --neg_number=0

CUDA_VISIBLE_DEVICES=0,1 python negative_cot_generation_vllm.py --domain='Office_Products' --num_gpus=2 --neg_number=1