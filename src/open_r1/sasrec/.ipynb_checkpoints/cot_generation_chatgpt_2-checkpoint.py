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

# os.environ['VLLM_USE_V1'] = '0'

# from huggingface_hub import login

# login(token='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')
dataset_name = 'amazon' #amazon
domain = 'Industrial_and_Scientific' #All_Beauty 'Grocery_and_Gourmet_Food' Industrial_and_Scientific'

def contains_chinese(text):
    # 한자의 유니코드 범위: U+4E00 ~ U+9FFF
    pattern = r"[\u4E00-\u9FFF]"
    return bool(re.search(pattern, text))  # 한자가 있으면 True, 없으면 False

def put_file_to_hdfs(local_file, hdfs_directory, hadoop_user_name):
    """
    local_file: 업로드할 로컬 파일 경로
    hdfs_directory: 업로드할 HDFS 디렉토리 경로
    hadoop_user_name: Hadoop에서 사용할 사용자명
    """
    # 셸 명령어를 한 줄로 작성하여 실행
    # 리눅스/맥OS 기준 => HADOOP_USER_NAME=my_hadoop_user hdfs dfs -put file /path/on/hdfs
    # Windows CMD라면 => set HADOOP_USER_NAME=my_hadoop_user && hdfs dfs -put file /path/on/hdfs
    # (아래 예시는 리눅스/맥OS 기준)
    command = f"HADOOP_USER_NAME={hadoop_user_name} hdfs dfs -put -f {local_file} {hdfs_directory}"
    
    # shell=True 설정으로 쉘 한 줄 명령 실행
    result = subprocess.run(command, shell=True, capture_output=True)

    if result.returncode == 0:
        print(f"파일 업로드 성공: {local_file} -> {hdfs_directory}")
    else:
        print("파일 업로드 실패:")
        print(result.stderr.decode("utf-8"))


system_prompt = f"""You are a recommendation expert who suggests the optimal next item by following a logical reasoning process based on the customer’s purchase history.
The customer will purchase the [Next Item] from the list of candidate items based on their given purchase history. Based on this, please follow the instructions below."""
    
def make_sft_conversation(example):

    instruction = f"""[Customer Purchase History] : {example['historyList']}
    \n[Candidates] : {example['candidates']}
    \n[Next Purchased Item] : {example['positive_item']}\n

(Instructions)
Step by step, explain why the customer will purchase the [Next Purchased Item] based on its [Customer Purchase History]. In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. 
For example, write it like this:
<think> your reasoning process </think>

(Caution) Please strictly follow the rules below:
1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
2. If there is little direct and logical relevance between the [Customer Purchase History] and the [Next Purchased Item], clearly state this using:
<think> relevance not applicable </think>
3. Write the reasoning process in no more than seven sentences.
"""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})

    return messages
        

def inference():
    print(domain)
    saved_model_name = 'gpt-4o-mini' #'gpt-4o-mini'#'gpt-4o-2024-11-20'                    
    def call_gpt(messages):
        client = OpenAI(
            api_key="23b46f4d-2010-4a67-a984-b73420003ae4",
            base_url="https://aihub-api.sktelecom.com/aihub/v2/sandbox",
            
        )
        response = client.chat.completions.create(
            model=saved_model_name,
            messages=messages,
            temperature=0.2,
            # token = '23b46f4d-2010-4a67-a984-b73420003ae4'
            # proxies=proxy_ours,
        )
        return response.choices[0].message.content

    # dataset_path = f"./{dataset_name}_dataset/{dataset_name}_subsc_cot_prompt_20250425" # seed용
    dataset_path = f"./amazon_dataset/raw_data/{dataset_name}_{domain}_raw_20250521"
    dataset = load_from_disk(dataset_path)
            
    
    
    rationals_name_ = f"""./{dataset_name}_dataset/rationals/rationals_list_{saved_model_name}_{domain}.jsonl"""  
    
    
    with open(rationals_name_, 'w', encoding='utf-8') as f:
        rationals = []
        for index in tqdm.tqdm(range(len(dataset['train']))):
            prompt = make_sft_conversation(dataset['train'][index])
            # print(prompt)
            print("="*70)
            output_text = call_gpt(prompt)

            print(output_text)
            record = {str(index): output_text}  # 🔥 인덱스를 문자열로
            f.write(json.dumps(record, ensure_ascii=False) + '\n')        
            rationals.append(output_text)
            # if index > 500:
            #     break

            # print(output_text[0].outputs[0].text)
            # rationals.append(output_text[0].outputs[0].text)
            # if index > 6:
            #     break
        
    # 파일에 저장 (각 요소를 개별 줄에 저장)
    
    rationals_name = f"""./{dataset_name}_dataset/rationals/rationals_list_{saved_model_name}_{domain}.json"""
    with open(rationals_name, "w") as f:
        json.dump(rationals, f)  # JSON 형식으로 저장    

    
    
if __name__ == "__main__":
    inference()