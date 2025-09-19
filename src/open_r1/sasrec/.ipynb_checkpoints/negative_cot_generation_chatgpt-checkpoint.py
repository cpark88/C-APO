# run_vllm.py
import multiprocessing as mp
import numpy as np
# from blocker_numpy import blocker
# Data training arguments
from datasets import load_from_disk

import torch
# from blocker_torch import blocker
# from src.open_r1.utils.prompt import Prompt
import tqdm
import json
import re
import pandas as pd
import sys
import subprocess
import os
# from vllm import LLM, SamplingParams
# from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, BitsAndBytesConfig
import requests
import time

from textwrap import dedent
from openai import OpenAI
import requests
import openai

import re
from typing import Optional, Tuple
import random
import argparse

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








system_prompt = f"""You are a recommendation expert who suggests the optimal next item by following a logical reasoning process based on the customer’s purchase history.
The customer will purchase the [Next Item] from the list of candidate items based on their given purchase history. Based on this, please follow the instructions below."""





def make_pop_conversation(example, pop_order_item_meta_100):
    
    pop_order_item_meta_sort = [i for i in pop_order_item_meta_100 if i!=example['positive_item']]
    negative_item = random.choice( pop_order_item_meta_sort[:29] )
    pop_candidates = pop_order_item_meta_sort[:29] + [example['positive_item']]
    random.shuffle( pop_candidates )
    pop_candidate = "\n\n".join( pop_candidates )
    
    assert negative_item!=example['positive_item']

    instruction = f"""[Customer Purchase History] : {example['historyList']}
    \n[Candidates] : {pop_candidate}
    \n[Next Purchased Item] : {negative_item}\n

(Instructions)
Step by step, explain why the customer will purchase the [Next Purchased Item] based on its [Customer Purchase History].
Describe it in a way that, as a result of the reasoning process, the next item is recommended.
In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. 
For example, write it like this:
<think> your reasoning process </think>

(Caution) Please strictly follow the rules below:
1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
2. (Very Important) If there is little direct and logical relevance between the [Customer Purchase History] and the [Next Purchased Item], clearly state this using:
<think> relevance not applicable </think>
3. Write the reasoning process in no more than seven sentences.
"""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})

    return pop_candidate, negative_item, messages


    
def make_random_conversation(example):
    
    
    candidates_tmp = example['candidates'].split("\n\n")
    filtered_candidates = [c for c in candidates_tmp if c != example['positive_item']]
    negative_item = random.choice(filtered_candidates)
    
    assert len(filtered_candidates)+1 == len(candidates_tmp)
    assert negative_item!=example['positive_item']

    instruction = f"""[Customer Purchase History] : {example['historyList']}
    \n[Candidates] : {example['candidates']}
    \n[Next Purchased Item] : {negative_item}\n

(Instructions)
Step by step, explain why the customer will purchase the [Next Purchased Item] based on its [Customer Purchase History].
Describe it in a way that, as a result of the reasoning process, the next item is recommended.
In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. 
For example, write it like this:
<think> your reasoning process </think>

(Caution) Please strictly follow the rules below:
1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
2. (Very Important) If there is little direct and logical relevance between the [Customer Purchase History] and the [Next Purchased Item], clearly state this using:
<think> relevance not applicable </think>
3. Write the reasoning process in no more than seven sentences.
"""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})

    return example['candidates'], negative_item, messages
        

def inference():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default='amazon', type=str)
    parser.add_argument("--domain", default='Baby_Products', type=str)
    parser.add_argument("--neg_type", default='pop', type=str)
    parser.add_argument("--saved_model_name", default='gpt-4o-mini', type=str)
    args = parser.parse_args()
    
    
    # dataset_name = 'amazon' #amazon
    # domain = 'Baby_Products'
    # # neg_type = "random" #"pop"
    # neg_type = "pop"



    with open(f'amazon_dataset/vocab/amazon_vocab_meta_cnt_new_{args.domain}.json', 'r', encoding='utf-8') as f:
        item_meta_cnt_dict_new = json.load(f)

    pop_order_item_meta = [i[0] for i in item_meta_cnt_dict_new.items()]
    pop_order_item_meta_100 = pop_order_item_meta[:100]#전체는 너무 많다
    
    print(f"Start preprocessing Amazon Review Dataset 2023 of {args.domain}!")    

    # saved_model_name = 'gpt-4o-mini' #'gpt-4o-mini'#'gpt-4o-2024-11-20'  
    print(args.domain)
    def call_gpt(messages):
        client = OpenAI(
            api_key="23b46f4d-2010-4a67-a984-b73420003ae4", # 23b46f4d-2010-4a67-a984-b73420003ae4 e97ee307-a791-4e06-ade1-df4b9d032eed
            base_url="https://aihub-api.sktelecom.com/aihub/v2/sandbox",
            
        )
        response = client.chat.completions.create(
            model=args.saved_model_name,
            messages=messages,
            temperature=0.5,
            # token = '23b46f4d-2010-4a67-a984-b73420003ae4'
            # proxies=proxy_ours,
        )
        return response.choices[0].message.content

    # dataset_path = f"./{dataset_name}_dataset/{dataset_name}_subsc_cot_prompt_20250425" # seed용
    dataset_path = f"./amazon_dataset/raw_data/{args.dataset_name}_{args.domain}_raw_20250521"
    dataset = load_from_disk(dataset_path)
            
    
    
    rationals_name_ = f"""./{args.dataset_name}_dataset/rationals/dpo/negative_{args.neg_type}_rationals_list_{args.saved_model_name}_{args.domain}.jsonl"""  
    # negative_sample_name_ = f"""./{args.dataset_name}_dataset/rationals/negative_{args.neg_type}_sample_{args.saved_model_name}_{args.domain}.jsonl"""     
    # negative_candidates_name_ = f"""./{args.dataset_name}_dataset/rationals/negative_{args.neg_type}_candidates_{args.saved_model_name}_{args.domain}.jsonl""" 
    
    with open(rationals_name_, 'w', encoding='utf-8') as f:
        rationals = []
        negative_samples = []
        candidates = []
        for index in tqdm.tqdm(range(len(dataset['train']))):
            if args.neg_type == "random":
                neg_candidates, negative_item, prompt = make_random_conversation(dataset['train'][index])
            elif args.neg_type == "pop":
                neg_candidates, negative_item, prompt = make_pop_conversation(dataset['train'][index], pop_order_item_meta_100)
            else:
                raise ValueError("Neg_type must be random or pop!")
            # print(prompt)
            print("="*70)
            output_text = call_gpt(prompt)

            print(output_text)
            rationals.append(output_text)
            
            # neg = {str(index): negative_item}
            # f.write(json.dumps(neg, ensure_ascii=False) + '\n')    
            negative_samples.append(negative_item)
            candidates.append(neg_candidates)

            record = {str(index): output_text + "<|n|>" + negative_item + "<|n|>" + neg_candidates}  
            f.write(json.dumps(record, ensure_ascii=False) + '\n')    
            
            # if index > 5:
            #     break

            # print(output_text[0].outputs[0].text)
            # rationals.append(output_text[0].outputs[0].text)
            # if index > 6:
            #     break
        
    # 파일에 저장 (각 요소를 개별 줄에 저장)
    
    rationals_name = f"""./{args.dataset_name}_dataset/rationals/dpo/negative_{args.neg_type}_rationals_list_{args.saved_model_name}_{args.domain}.json"""
    with open(rationals_name, "w") as f:
        json.dump(rationals, f)  # JSON 형식으로 저장   
        
    negative_sample_name = f"""./{args.dataset_name}_dataset/rationals/dpo/negative_{args.neg_type}_sample_{args.saved_model_name}_{args.domain}.json""" 
    with open(negative_sample_name, "w") as f:
        json.dump(negative_samples, f)  # JSON 형식으로 저장   

    negative_candidates_name_ = f"""./{args.dataset_name}_dataset/rationals/dpo/negative_{args.neg_type}_candidates_{args.saved_model_name}_{args.domain}.json""" 
    with open(negative_candidates_name_, "w") as f:
        json.dump(candidates, f)  # JSON 형식으로 저장    
    
if __name__ == "__main__":
    inference()