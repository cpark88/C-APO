DOMAIN_NAME="Musical_Instruments"
LOG_SAVE_PATH="./output_dir/"${DOMAIN_NAME}"/result.txt"

# CUDA_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=2 --master_port=1234 train_reco.py \
# --data_name 'amazon' \
# --domain "${DOMAIN_NAME}" \
# --bf16 True \
# --num_train_epochs 50 \
# --per_device_train_batch_size 2048 \
# --per_device_eval_batch_size 4 \
# --gradient_accumulation_steps 1 \
# --save_strategy "steps" \
# --save_steps 20 \
# --save_total_limit 1 \
# --weight_decay 0. \
# --warmup_ratio 0.03 \
# --lr_scheduler_type "cosine" \
# --logging_steps 1 \
# --logging_strategy "steps" \
# --tf32 True \
# --learning_rate 1e-3 \
# --model_max_length 100 \
# --neg_sample_type 'basic' \
# --data_path "./amazon_dataset/sasrec_dataset/amazon_"${DOMAIN_NAME}"_sasrec_train_20250521.json" \
# --output_dir "./output_dir/"${DOMAIN_NAME}"/" | tee train_output_test_sasrec.log 


torchrun --nproc_per_node=1 --master_port=1234 eval_reco.py \
--data_name 'amazon' \
--domain "${DOMAIN_NAME}" \
--bf16 True \
--tf32 True \
--model_max_length 100 \
--neg_sample_type='basic' \
--data_path "./amazon_dataset/sasrec_dataset/amazon_"${DOMAIN_NAME}"_sasrec_test_20250521.json" \
--pretrained_model_path "./output_dir/"${DOMAIN_NAME}"/" \
2>&1 | tee "$LOG_SAVE_PATH"