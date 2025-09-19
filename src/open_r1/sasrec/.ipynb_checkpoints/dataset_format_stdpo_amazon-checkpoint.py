####################
# 구독 데이터 만들기 위한 prompt 함수
####################
import re
import random



def make_tdpo_json(example, case, task, domain):
    system_prompt = f"""You are a recommendation expert who suggests the optimal next item based on the customer’s purchase history."""        
    if case == 'case1': # 규격 x, 세일즈톡 x, 리즈닝 o       
        input_template_1 = f"""[Purchase History]: {example['historyList']}\n"""
        #아래는 다 같음
        candidate_pos_template = f"""[Candidate List]: {example['candidates']}\n"""
        candidate_hard_neg_template = f"""[Candidate List]: {example['rejected_hard_candidates']}\n"""
        candidate_easy_neg_template = f"""[Candidate List]: {example['rejected_easy_candidates']}\n"""
        
        input_template_2 = f"""***Instruction***
        - Based on the [Purchase History], use your logical reasoning process to identify the single most suitable item for this customer from the [Candidate List]. Then, include your reasoning inside the <think> your reasoning process </think> tag and the recommended item title inside the <item_nm> recommended item title </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.
        - When deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly.

        Each sample must follow this structure:
        <think> your reasoning process </think> # reasoning process about the recommended item
        <item_nm> recommended item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items"""

        
        if task == 'finetuning':
            output_template_pos = f"""<think> {example['chosen_reasoning_process']} </think> <item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""
            
            output_template_hard_neg = f"""<think> {example['rejected_hard_reasoning_process']} </think> <item_nm> {example['rejected_hard_item_title']} </item_nm> <item_id> {example['rejected_hard_item_title_id']} </item_id>"""
            
            output_template_easy_neg = f"""<think> {example['rejected_easy_reasoning_process']} </think> <item_nm> {example['rejected_easy_item_title']} </item_nm> <item_id> {example['rejected_easy_item_title_id']} </item_id>"""
        
        
    elif case == 'case2': #규격 x, 세일즈톡 x, 리즈닝 x (only 추천)        
        input_template_1 = f"""[Purchase History]: {example['historyList']}\n"""
        
        candidate_pos_template = f"""[Candidate List]: {example['candidates']}\n"""
        candidate_hard_neg_template = f"""[Candidate List]: {example['rejected_hard_candidates']}\n"""
        candidate_easy_neg_template = f"""[Candidate List]: {example['rejected_easy_candidates']}\n"""  
        
        
        input_template_2 = f"""***Instruction***
        - Based on the [Purchase History], identify the single most suitable item for this customer from the [Candidate List]. Then, place it inside the <item_nm> recommended item </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.

        Each sample must follow this structure:
        <item_nm> recommnded item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items
        """
        
        
        
        if task == 'finetuning':
            output_template_pos = f"""<item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""
            output_template_hard_neg = f"""<item_nm> {example['rejected_hard_item_title']} </item_nm> <item_id> {example['rejected_hard_item_title_id']} </item_id>"""
            output_template_easy_neg = f"""<item_nm> {example['rejected_easy_item_title']} </item_nm> <item_id> {example['rejected_easy_item_title_id']} </item_id>"""

            
    elif case == 'case3': # 규격 x, 세일즈톡 x, 리즈닝 o -- test용
        input_template_1 = f"""[Purchase History]: {example['historyList']}\n"""
        candidate_pos_template = f"""[Candidate List]: {example['candidates']}\n"""
        candidate_hard_neg_template = f"""[Candidate List]: {example['rejected_hard_candidates']}\n"""
        candidate_easy_neg_template = f"""[Candidate List]: {example['rejected_easy_candidates']}\n"""
        
        input_template_2 = f"""***Instruction***
        - Based on the [Purchase History], use your logical reasoning process to identify the single most suitable item for this customer from the [Candidate List]. Then, include your reasoning inside the <think> your reasoning process </think> tag and the recommended item title inside the <item_nm> recommended item title </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.
        - When deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly.

        Each sample must follow this structure:
        <think> your reasoning process </think> # reasoning process about the recommended item
        <item_nm> recommended item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items"""
        
        if task == 'finetuning': # reasoning은 따로 없어도 됨.
            output_template_pos = f"""<item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""
            output_template_hard_neg = f"""<item_nm> {example['rejected_hard_item_title']} </item_nm> <item_id> {example['rejected_hard_item_title_id']} </item_id>"""
            output_template_easy_neg = f"""<item_nm> {example['rejected_easy_item_title']} </item_nm> <item_id> {example['rejected_easy_item_title_id']} </item_id>"""

            
            
    else:
        raise ValueError(f"Unexpected value: {case}")
        

    
    if task == 'finetuning':
    
        return {"prompt_type" : "recommendation", "product_type" : f"{domain}", "system_prompt": system_prompt, "input_1" : input_template_1, "candidate_pos" : candidate_pos_template, "candidate_hard_neg": candidate_hard_neg_template, "candidate_easy_neg": candidate_easy_neg_template, "input_2": input_template_2,  "output_pos" : output_template_pos, "output_hard_neg": output_template_hard_neg, "output_easy_neg": output_template_easy_neg, "chosen_rating" : example['chosen_rating'], "rejected_hard_rating": example['rejected_hard_rating'], "rejected_easy_rating": example['rejected_easy_rating']}
      
    elif task == 'inference':
    
        return {"prompt_type" : "recommendation", "product_type" : f"{domain}", "system_prompt": system_prompt, "input_1" : input_template_1, "candidate_pos" : candidate_pos_template, "candidate_neg": candidate_neg_template, "input_2": input_template_2}