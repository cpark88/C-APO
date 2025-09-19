# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
DPO script for decoder language models.

Usage:

# Full training
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-7 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns

# LoRA:
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns \
    --use_peft \
    --lora_r 32 \
    --lora_alpha 16
"""

import logging
import os
import sys

import datasets
import torch
import transformers
from datasets import load_dataset, load_from_disk
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from src.open_r1.configs import SFTConfig, DPOConfig
from src.open_r1.utils import get_tokenizer, get_model
from src.open_r1.utils.callbacks import get_callbacks
from src.open_r1.utils.wandb_logging import init_wandb_training

from trl import (
    ModelConfig,
    ScriptArguments,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    DataCollatorForCompletionOnlyLM,
    # DPOConfig,
)

# from src.open_r1.utils.prompt import Prompt
from datasets import Dataset
import json



import os
import torch
import re
import random

from peft import get_peft_model, get_peft_model_state_dict, LoraConfig, TaskType, PeftModel
from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset, load_from_disk
from trl import DPOTrainer
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
# from utils import find_all_linear_names, print_trainable_parameters
from transformers import LlamaForCausalLM, LlamaTokenizer

from src.open_r1.utils.prompt import Prompt
import random

import torch
import bitsandbytes as bnb
from accelerate import Accelerator
from datasets import Dataset, DatasetDict
from huggingface_hub import login

logger = logging.getLogger(__name__)

os.environ['VLLM_USE_V1'] = '0'

login(token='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')


import re
from typing import Optional, Tuple

def extract_tagged_item_info(text: str) -> Optional[Tuple[str, str]]:
    """
    Extracts the full <item_nm>...</item_nm> and <item_id>...</item_id> strings including tags.

    Args:
        text (str): Input string containing <item_nm> and <item_id> tags.

    Returns:
        Optional[Tuple[str, str]]: A tuple of (tagged_item_nm, tagged_item_id) if found, otherwise None.
    """
    item_name_match = re.search(r'(<item_nm>.*?</item_nm>)', text, re.DOTALL)
    item_id_match = re.search(r'(<item_id>.*?</item_id>)', text, re.DOTALL)

    if item_name_match and item_id_match:
        return item_name_match.group(1), item_id_match.group(1)
    return None

def extract_item_id_from_tag(text):
    pattern = r"<item_id>\s*(.*?)\s*</item_id>"
    match = re.search(pattern, text)
    if match:
        return match.group(1).strip()
    return None

def extract_title_itemid_pairs(text, exclude_ids=None):
    if exclude_ids is None:
        exclude_ids = []

    pattern = r"title:([^\n]+?)\s+- item_id:([^\s\\]+)"
    matches = re.findall(pattern, text)

    # 제외할 ID가 포함된 경우는 필터링
    filtered = [
        (title.strip(), item_id.strip())
        for title, item_id in matches
        if item_id.strip() not in exclude_ids
    ]
    return filtered



def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    os.environ["WANDB_MODE"] = "offline"
    set_seed(training_args.seed)        
    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    domain = training_args.domain #"Amazon_Fashion"
    dataset_train = []


    # case1: rationales + items
    
    # with open(f"./src/open_r1/sasrec/amazon_dataset/llm_dataset/amazon_{domain}_llm_train_case_1_20250521.json", 'r', encoding='utf-8') as f:
    #     dataset_train_1 = json.load(f)
    #     print("train1:", len(dataset_train_1))
    #     random.shuffle(dataset_train_1)
    #     dataset_train_1 = dataset_train_1[:500]
    #     dataset_train.extend(dataset_train_1)
        
        
    with open(f"./src/open_r1/sasrec/amazon_dataset/llm_dataset/amazon_{domain}_llm_train_dpo_case_1_20250521.json", 'r', encoding='utf-8') as f:
        dataset_train_1 = json.load(f)
        dataset_train_1 = [item for item in dataset_train_1 if item.get("neg_type") == "random"]
        print("train1:", len(dataset_train_1))
        random.shuffle(dataset_train_1)
        # dataset_train_1 = dataset_train_1[:500]
        dataset_train.extend(dataset_train_1)
        
    # with open(f"./src/open_r1/sasrec/amazon_dataset/llm_dataset/amazon_{domain}_llm_test_20250521.json", 'r', encoding='utf-8') as f:
    #     dataset_test = json.load(f)
    #     random.shuffle(dataset_test)
    #     dataset_test = dataset_test[:500]  
        
        
    dataset_train = Dataset.from_list(dataset_train)
    # dataset_test = Dataset.from_list(dataset_test)
    
    dataset = DatasetDict({
                "train": dataset_train,
                "test": None})

    
    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)
    # tokenizer.pad_token = tokenizer.eos_token #향후 뺴야함.
    
    ################
    # Load datasets
    ################
#     #only ID
#     def make_dpo_conversation(example):
#         base_messages = []
#         base_messages.append({"role": "user", "content": example["system_prompt"] + example["input"]}) #user context

#         positive_item_nm, positive_item_id = extract_tagged_item_info(example['output'])
#         chosen_answer = positive_item_nm + " "+ positive_item_id 


#         positive_item_id_only = extract_item_id_from_tag(positive_item_id)
#         neg_item_nm, neg_item_id = random.choice( extract_title_itemid_pairs( example["input"].split(
#             "[Candidate List]: ")[1].split("***Instruction***")[0], positive_item_id_only ) )

#         rejected_answer = "<item_nm> "+neg_item_nm+" </item_nm>"+" <item_id> "+neg_item_id+" </item_id>"



#         chosen_messages = base_messages + [{"role": "assistant", "content": chosen_answer+ tokenizer.eos_token}]
#         rejected_messages = base_messages + [{"role": "assistant", "content": rejected_answer+ tokenizer.eos_token}]
#         return {
#             # "prompt": base_messages,
#             "chosen": chosen_messages,
#             "rejected": rejected_messages
#         }
    
    
    
    def make_dpo_conversation(example):


        # chosen_instruction = example["system_prompt"] + '\n' + example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]
        # reject_instruction = example["system_prompt"] + '\n' + example["input_1"] + '\n\n' + example["candidate_neg"] + '\n\n' + example["input_2"]
        
        
        system_prompt =  [{"role": "system", "content": example["system_prompt"]}]
        
        chosen_answer = example["output_pos"]
        rejected_answer = example["output_neg"]

        # chosen_messages = [{"role": "user", "content": example["system_prompt"] + '\n' + example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]}] + [{"role": "assistant", "content": chosen_answer}]
        # rejected_messages = [{"role": "user", "content": example["system_prompt"] + '\n' + example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]}] + [{"role": "assistant", "content": rejected_answer}]
        
        
        
        chosen_messages = system_prompt + [{"role": "user", "content": example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]}] + [{"role": "assistant", "content": chosen_answer + '<eos>'}]
        rejected_messages = system_prompt + [{"role": "user", "content": example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]}] + [{"role": "assistant", "content": rejected_answer + '<eos>'}]
        
        
        # neg_type==random이면 candidate는 pos와 동일함.
        return {
            # "prompt": system_prompt + [{"role": "user", "content": example["input_1"] + '\n\n' + example["candidate_pos"] + '\n\n' + example["input_2"]}],
            "chosen": chosen_messages,
            "rejected": rejected_messages
        }
    
    data_seed = 42
    # dataset['train'] = dataset['train'].shuffle(42).map(make_sft_conversation)
    dataset['train'] = dataset['train'].shuffle(42).map(make_dpo_conversation) # curriculum no shuffle
    # dataset['test'] = dataset['test'].shuffle(42).map(make_dpo_conversation)
    print(dataset['train']['rejected'][0])
    


#     # Model arguments
#     training_args.model_name_or_path = f"""/home/jovyan/cp-gpu-4-datavol-one-model/one-model-v4/one_model_v4_work/open-r1_20250411/data/google_gemma-3-1b-it_sft_003_amazon_{training_args.domain}_lora"""
#     training_args.hub_model_id = f"""google_gemma-3-1b-it_dpo_001_amazon_{training_args.domain}"""
#     training_args.output_dir = f"""data/google_gemma-3-1b-it_dpo_001_amazon_{training_args.domain}"""
    
    
    
    ###################
    # Load model
    ###################
    logger.info("*** Loading model ***")
    base_model = get_model(model_args, training_args)
    

    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
        )
    else:
        ref_model = None
    # # Alphaca Style
    # # response_template = "<|im_start|>assistant"
    # response_template = "<start_of_turn>model"
    # collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)#, pad_to_multiple_of=8)  
    
    trainer = DPOTrainer(
        model = base_model,
        ref_model = ref_model, #reference_model,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )


    ###############
    # Training loop
    ###############
    
    
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["open-r1"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        # trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dataset[script_args.dataset_test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, DPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
