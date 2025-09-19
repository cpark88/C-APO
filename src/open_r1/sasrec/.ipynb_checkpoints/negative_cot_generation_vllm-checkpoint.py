# run_vllm.py
import multiprocessing as mp
import numpy as np
# Data training arguments
from datasets import load_from_disk

import torch
import tqdm
import json
import re
import pandas as pd
import sys
import subprocess
import os
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, BitsAndBytesConfig
# from transformers import AutoProcessor, Gemma3ForConditionalGeneration

import re
from typing import Optional, Tuple
import random
import argparse
os.environ['VLLM_USE_V1'] = '0'

from huggingface_hub import login

login(token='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')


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










def inference():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default='amazon', type=str)
    parser.add_argument("--domain", default='Baby_Products', type=str)
    parser.add_argument("--neg_type", default='random', type=str)
    parser.add_argument("--saved_model_name", default='google_gemma-3-27b-it', type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_gpus", default=1, type=int)
    parser.add_argument("--neg_number", default=0, type=int)
    args = parser.parse_args()



    dataset_name = args.dataset_name
    domain = args.domain
    neg_type = args.neg_type
    saved_model_name = args.saved_model_name.replace("_","/")
    batch_size = args.batch_size
    num_gpus = args.num_gpus
    neg_number = str(args.neg_number)
    
    with open(f'amazon_dataset/vocab/amazon_vocab_meta_cnt_new_{domain}.json', 'r', encoding='utf-8') as f:
        item_meta_cnt_dict_new = json.load(f)

    pop_order_item_meta = [i[0] for i in item_meta_cnt_dict_new.items()]
    pop_order_item_meta_100 = pop_order_item_meta[:100]#전체는 너무 많다
    
    print(f"Start preprocessing Amazon Review Dataset 2023 of {domain}!")
    
    
    # LogitsProcessor를 적용한 샘플링 파라미터
    sampling_params_with_processor = SamplingParams(
        temperature=0.7,  # 창의적 생성 조정
        top_k=50,  # 확률이 높은 k개만 선택
        top_p=0.9,  # 누적 확률이 p 이상이면 중단
        repetition_penalty=1.1,  # 중복 단어 방지
        max_tokens=5000,
        stop = ['</item_id>'], # 어차피 뒤에서 자름
    )    
    
    llm = LLM(model=saved_model_name, max_model_len=13000, tensor_parallel_size=num_gpus, dtype=torch.bfloat16, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()

    system_prompt = f"""You are a recommendation expert tasked with generating a rationale for the next item purchased by a customer, based on their prior behavior. Your explanation should be grounded in the causal relationship between the customer’s previous actions and the actual next item. The customer will purchase the [Next Item] from the list of candidate items based on their given purchase history. Based on this, please follow the instructions below."""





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

        return [pop_candidate, negative_item, tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)]



#     def make_random_conversation(example):


#         candidates_tmp = example['candidates'].split("\n\n")
#         filtered_candidates = [c for c in candidates_tmp if c != example['positive_item']]
#         negative_item = random.choice(filtered_candidates)

#         assert len(filtered_candidates)+1 == len(candidates_tmp)
#         assert negative_item!=example['positive_item']

#         instruction = f"""[Customer Purchase History] : {example['historyList']}
#         \n[Candidates] : {example['candidates']}
#         \n[Next Purchased Item] : {negative_item}\n

#     (Instructions)
#     Step by step, explain why the customer will purchase the [Next Purchased Item] based on its [Customer Purchase History].
#     Describe it in a way that, as a result of the reasoning process, the next item is recommended.
#     In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. 
#     For example, write it like this:
#     <think> your reasoning process </think>

#     (Caution) Please strictly follow the rules below:
#     1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
#     2. (Very Important) If there is little direct and logical relevance between the [Customer Purchase History] and the [Next Purchased Item], clearly state this using:
#     <think> relevance not applicable </think>
#     3. Write the reasoning process in no more than seven sentences.
#     """
#         messages = []
#         if system_prompt is not None:
#             messages.append({"role": "system", "content": system_prompt})
#         messages.append({"role": "user", "content": instruction})

#         return [example['candidates'], negative_item, tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)] 


#     def make_random_conversation(example):

#         random.seed(args.neg_number)
#         candidates_tmp = example['candidates'].split("\n\n")
#         filtered_candidates = [c for c in candidates_tmp if c != example['positive_item']]
#         negative_item = random.choice(filtered_candidates)

#         assert len(filtered_candidates)+1 == len(candidates_tmp)
#         assert negative_item!=example['positive_item']

#         instruction = f"""[Customer Purchase History] : {example['historyList']}
#         \n[Candidates] : {example['candidates']}
#         \n[Next Purchased Item] : {negative_item}\n

#     (Instructions)
#     Step by step, explain why the customer will purchase the [Next Purchased Item] based on its [Customer Purchase History].
#     Describe it in a way that, as a result of the reasoning process, the next item is recommended.
#     In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. Also, evaluate the logical coherence between the user’s behavior and the next item on a scale from 1 to 5 (1: very weak, 2: weak, 3: neutral, 4: strong, 5: very strong), and insert the score within the <rating> tag.
#     For example, write it like this:
#     <think> your reasoning process </think> <rating> the degree of the logical coherence </rating>

#     (Caution) Please strictly follow the rules below:
#     1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
#     2. (Very Important) If there is little direct and logical relevance between the [Customer Purchase History] and the [Next Purchased Item], clearly state this using:
#     <think> relevance not applicable </think>
#     3. Write the reasoning process in no more than seven sentences.
#     """
#         messages = []
#         if system_prompt is not None:
#             messages.append({"role": "system", "content": system_prompt})
#         messages.append({"role": "user", "content": instruction})

#         return [example['candidates'], negative_item, tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)] 

    def make_random_conversation(example):

        random.seed(args.neg_number*100)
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
    In particular, when deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly. Think about the logical relevance (reasoning process) between the customer’s purchase history and the [Next Purchased Item]. Also, evaluate the logical coherence between the user’s behavior and the next item on a scale from 1 to 7 (1: Very Weak - No connection, 2: Weak - Poorly justified, 3: Slightly Weak - Minimal relevance, 4: Neutral - Ambiguous or marginally related, 5: Slightly Strong - Generally aligned, 6: Strong - Well aligned and logical, 7: Very Strong - Highly coherent and contextually perfect), and insert the score within the <rating> tag. Be critical, not generous.
    For example, write it like this:
    <think> your reasoning process </think> <rating> the degree of the logical coherence </rating>

    (Caution) Please strictly follow the rules below:
    1. When judging relevance, focus only on the purchased items and reviews in [Customer Purchase History]. Avoid inserting your own assumptions.
    2. (Very Important) Be **strict**. Be critical, not generous.
    3. Write the reasoning process in no more than seven sentences.
    """
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": instruction})

        return [example['candidates'], negative_item, tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)] 

    
    
    
    
    dataset_path = f"./amazon_dataset/raw_data/{dataset_name}_{domain}_raw_20250521"
    dataset = load_from_disk(dataset_path)

    
    
    

    if args.neg_type == "random":
        outputs_ = [make_random_conversation(x) for x in dataset['train']] # [ [neg_can, neg_item, prompt], [neg_can, neg_item, prompt],... ]
        
        neg_candidates = [i[0] for i in outputs_]
        negative_item = [i[1] for i in outputs_]
        prompts = [i[2] for i in outputs_]
        
    elif args.neg_type == "pop":
        outputs_ = [make_pop_conversation(x, pop_order_item_meta_100) for x in dataset['train']]
        neg_candidates = [i[0] for i in outputs_]
        negative_item = [i[1] for i in outputs_]
        prompts = [i[2] for i in outputs_]
    else:
        raise ValueError("Neg_type must be random or pop!")    
   
    # 배치 크기 설정
    # batch_size = 128
    
    # neg_candidates, negative_item, prompts
    saved_model_name_2 = saved_model_name.replace("/","_")
    rationals_name_ = f"""./{dataset_name}_dataset/rationales/dpo/negative_{neg_type}_rationals_list_{saved_model_name_2}_{domain}_{neg_number}.jsonl""" 
    with open(rationals_name_, 'w', encoding='utf-8') as f:
        rationals = []
        rationals_ = []
        
        # 배치 추론 루프
        for index in tqdm.tqdm(range(0, len(prompts), batch_size)):
            
            batch_prompts = prompts[index:index + batch_size]
            # print(batch_prompts[0])
            output_text = llm.generate(batch_prompts, sampling_params_with_processor)
            output_text = [x.outputs[0].text for x in output_text]
            print(output_text[3])
            
            for j, output in enumerate(output_text):
                record = {str(index): output}
                rationals.append(record)
                f.write(json.dumps(record, ensure_ascii=False) + '\n')   
                
            rationals_.extend(output_text)
            
            # if index>1:
            #     break
            
    # 파일에 저장 (각 요소를 개별 줄에 저장)
    
    rationals_name = f"""./{args.dataset_name}_dataset/rationales/dpo/negative_{neg_type}_rationals_list_{saved_model_name_2}_{domain}_{neg_number}.json"""
    with open(rationals_name, "w") as f:
        json.dump(rationals, f)  # JSON 형식으로 저장   
        
    negative_sample_name = f"""./{args.dataset_name}_dataset/rationales/dpo/negative_{neg_type}_sample_{saved_model_name_2}_{domain}_{neg_number}.json""" 
    with open(negative_sample_name, "w") as f:
        json.dump(negative_item, f)  # JSON 형식으로 저장   

    negative_candidates_name_ = f"""./{args.dataset_name}_dataset/rationales/dpo/negative_{neg_type}_candidates_{saved_model_name_2}_{domain}_{neg_number}.json""" 
    with open(negative_candidates_name_, "w") as f:
        json.dump(neg_candidates, f)  # JSON 형식으로 저장              
            



    
if __name__ == "__main__":
    inference()