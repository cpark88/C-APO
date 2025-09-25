#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# Author      : -
# Email       : -
# Date        : 2025-09-23
# Description : SFT script
# License     : -
# -----------------------------------------------------------------------------

import logging
import os
import sys
import json

import datasets
import torch
import transformers
from datasets import load_dataset, load_from_disk
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from trl import DataCollatorForCompletionOnlyLM
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoConfig
import random
from datasets import Dataset, DatasetDict
from huggingface_hub import login

from src.open_r1.configs import SFTConfig
from src.open_r1.utils import get_tokenizer, get_model
from src.open_r1.utils.callbacks import get_callbacks
from src.open_r1.utils.wandb_logging import init_wandb_training

logger = logging.getLogger(__name__)

os.environ['VLLM_USE_V1'] = '0'

login(token='XXX')


def main(script_args, training_args, model_args):
    
    os.environ["WANDB_MODE"] = "offline"
    # Set seed for reproducibility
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


        
    ################
    # Load datasets
    ################
    domain = training_args.domain
    dataset_train = []

    with open(f"./src/open_r1/rationales/amazon_dataset/llm_dataset/amazon_{domain}_llm_train_case_1_20250521_sample.json", 'r', encoding='utf-8') as f:
        dataset_train_1 = json.load(f)
        random.shuffle(dataset_train_1)
        print("train3:", len(dataset_train_1))
        dataset_train.extend(dataset_train_1)
    random.shuffle(dataset_train)
        
    with open(f"./src/open_r1/rationales/amazon_dataset/llm_dataset/amazon_{domain}_llm_test_20250521_sample.json", 'r', encoding='utf-8') as f:
        dataset_test = json.load(f)
        random.shuffle(dataset_test)
        dataset_test = dataset_test[:100]  
        
    
    dataset_train = Dataset.from_list(dataset_train)
    dataset_test = Dataset.from_list(dataset_test)
    
    dataset = DatasetDict({
                "train": dataset_train,
                "test": dataset_test})

    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)


    ###################
    # Load model
    ###################
    logger.info("*** Loading model ***")
    model = get_model(model_args, training_args)
    
    
    ################
    # chat-template
    ################
    
    # amazon case
    def make_sft_conversation(example, prompt_column: str = 'input', completion_column: str = 'output', add_generation_prompt = False):
        prompt = []

        prompt.append({"role": "system", "content": example["system_prompt"]})        
        prompt.append({"role": "user", "content": example[prompt_column]})
        prompt.append({"role": "assistant", "content": example[completion_column] + tokenizer.eos_token})
        return {'text':tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=add_generation_prompt)}
    

    
    data_seed = 42
    dataset['train'] = dataset['train'].shuffle(42).map(make_sft_conversation) # curriculum no shuffle
    dataset['test'] = dataset['test'].shuffle(42).map(make_sft_conversation)
    print(dataset['train']['text'][0])
    
    ############################
    # Initialize the SFT Trainer
    ############################
    # Alphaca Style
    # response_template = "<|im_start|>assistant" #qwen style
    response_template = "<start_of_turn>model" #gemma style
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split],# if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
        data_collator=collator,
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
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)