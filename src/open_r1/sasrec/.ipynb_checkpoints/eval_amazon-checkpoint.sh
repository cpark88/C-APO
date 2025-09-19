DOMAIN_NAME="Grocery_and_Gourmet_Food"

torchrun --nproc_per_node=1 --master_port=1234 eval_reco.py \
--data_name 'amazon' \
--domain "$DOMAIN_NAME" \
--bf16 True \
--tf32 True \
--model_max_length 100 \
--neg_sample_type='basic' \
--data_path "./amazon_dataset/amazon_"$DOMAIN_NAME"_sasrec_test_20250521.json" \
--pretrained_model_path "./output_dir/"$DOMAIN_NAME"/checkpoint-80/model.safetensors"