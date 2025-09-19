# run_vllm.py
import multiprocessing as mp
import numpy as np
from blocker_numpy import blocker
# Data training arguments
from datasets import load_from_disk

import torch
# from blocker_torch import blocker
from src.open_r1.utils.prompt import Prompt
import tqdm
import json
import re
import pandas as pd
import sys
import subprocess
import os
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, BitsAndBytesConfig
import requests
import time

from textwrap import dedent
from openai import OpenAI
import requests

os.environ['VLLM_USE_V1'] = '0'

from huggingface_hub import login

login(token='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')
dataset_name = 'skt' #amazon


system_prompt = f"""You are a marketing expert who infers causal relationships between customer characteristics and the items they have subscribed to, in order to generate effective marketing messages.
고객은 주어진 [고객특성]을 기반으로 [후보 아이템 리스트] 중에서 [가입 아이템]을 실제로 가입했어. 이를 토대로 다음 지시사항에 따라줘."""
    
def make_sft_conversation(example):

    instruction = f"""[고객특성] : {example['mno_profile_feature']}
    \n[후보 아이템 리스트] : {example['itemList']}
    \n[실제 가입 아이템] : {example['positive_item_full']}\n

(지시사항)
*Step1: [고객특성]의 주요하고 일관된 특징을 도출하여 요약해줘. 불필요한 고객특성들은 고려하지 않아도 돼.\n
*Step2: 왜 이 고객이 [가입 아이템]을 가입했는지에 대해 [가입 아이템]의 특징과 Step1에서 요약된 고객 특성사이의 논리적 관련성 reasoning process를 step by step으로 생각하고, 만약 관련성이 매우 높다면 1~2문장 이내의 직관적이고 설득력 있는 마케팅 문구를 생성해줘. 주로 [고객특성] 중 관심사에 초점을 맞춰줘.
예를 들어, 고객 특성과 가입 아이템 특성의 관련성이 매우 매우 매우 높을 경우에만 <think> 너의 reasoning process </think> <sales> 마케팅 문구 </sales> 와 같이 작성해줘.
그외 대부분의 관련성이 그렇게 높지 않은 경우들은 그냥 <think> 관련성 적음 </think> <sales> 없음 </sales> 으로 작성해줘.

(주의) 그리고 다음 규칙을 반드시 지켜줘.
1. 관련성을 판단할 때 고객 특성 중 관심사 위주로 봐야해. 너의 추론을 넣지 말고 이들 사이의 직관적이고 단순한 관계만 봐줘. 
2. 마케팅 문구 내에는 고객의 주요 특성, 그리고 가입 아이템명이 반드시 포함돼 있어야 하지만 성별, 연령, SKT 가입기간은 제외해줘.
3. 이 고객이 가입한 아이템에 대해서만 <think> </think> <sales> </sales> 형태로 한번만 추론하되, 대부분의 경우 고객 특성과 가입 아이템의 직관적, 직접적 관련성은 매우 적다는 점을 명심하고 이럴 경우 꼭 <think> 관련성 적음 </think> <sales> 없음 </sales> 으로 작성해줘."""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})

    return messages
        



def inference():
    saved_model_name = 'gpt-4o-mini' #'gpt-4o-mini'#'gpt-4o-2024-11-20'                    
    def call_gpt(messages):
        client = OpenAI(
            api_key="23b46f4d-2010-4a67-a984-b73420003ae4",
            base_url="https://aihub-api.sktelecom.com/aihub/v2/sandbox",
        )
        response = client.chat.completions.create(
            model=saved_model_name,
            messages=messages,
            temperature=0.4 #0.2
        )
        return response.choices[0].message.content

    # dataset_path = f"./{dataset_name}_dataset/{dataset_name}_subsc_cot_prompt_20250425" # seed용
    dataset_path = f"./{dataset_name}_dataset/{dataset_name}_subsc_sft_prompt_20250604"
    dataset = load_from_disk(dataset_path)
            
    
    
    rationals_name_ = f"""./{dataset_name}_dataset/rationals/rationals_list_{saved_model_name}_gudok_20250604.jsonl"""  
    
    
    with open(rationals_name_, 'w', encoding='utf-8') as f:
        rationals = []
        for index in tqdm.tqdm(range(len(dataset['train']))):
            prompt = make_sft_conversation(dataset['train'][index])
            # print(prompt)
            print("="*70)
            output_text = call_gpt(prompt)

            print(output_text)
            record = {str(index): output_text}  
            f.write(json.dumps(record, ensure_ascii=False) + '\n')        
            rationals.append(output_text)
            # if index > 500:
            #     break

            # print(output_text[0].outputs[0].text)
            # rationals.append(output_text[0].outputs[0].text)
            # if index > 6:
            #     break
        
    # 파일에 저장 (각 요소를 개별 줄에 저장)
    
    rationals_name = f"""./{dataset_name}_dataset/rationals/rationals_list_{saved_model_name}_gudok_20250604.json"""
    with open(rationals_name, "w") as f:
        json.dump(rationals, f)  # JSON 형식으로 저장    

    
    
if __name__ == "__main__":
    inference()