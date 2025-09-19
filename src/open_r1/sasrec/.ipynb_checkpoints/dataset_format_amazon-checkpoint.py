####################
# 구독 데이터 만들기 위한 prompt 함수
####################
import re
import random



def make_sft_json(example, case, task, domain):
    system_prompt = f"""You are a recommendation expert who suggests the optimal next item based on the customer’s purchase history."""
    system_prompt_meta = f"""You are an expert with in-depth knowledge of the Amazon Shopping Review dataset."""
    
        
    if case == 'case1': # 규격 x, 세일즈톡 x, 리즈닝 o
        subtask='-'        
        input_template = f"""[Purchase History] : {example['historyList']}\n
        [Candidate List]: {example['candidates']}\n
        ***Instruction***
        - Based on the [Purchase History], use your logical reasoning process to identify the single most suitable item for this customer from the [Candidate List]. Then, include your reasoning inside the <think> your reasoning process </think> tag and the recommended item title inside the <item_nm> recommended item title </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.
        - When deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly.

        Each sample must follow this structure:
        <think> your reasoning process </think> # reasoning process about the recommended item
        <item_nm> recommended item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items"""
        
        if task == 'finetuning':
            output_template = f"""<think> {example['reasoning_process']} </think> <item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""
        
        
    elif case == 'case2': #규격 x, 세일즈톡 x, 리즈닝 x (only 추천)
        subtask='-'        
        input_template = f"""[Purchase History] : {example['historyList']}\n
        [Candidate List]: {example['candidates']}\n
        ***Instruction***
        - Based on the [Purchase History], identify the single most suitable item for this customer from the [Candidate List]. Then, place it inside the <item_nm> recommended item </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.

        Each sample must follow this structure:
        <item_nm> recommnded item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items
        """
        if task == 'finetuning':
            output_template = f"""<item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""

            
    elif case == 'case3': # 규격 x, 세일즈톡 x, 리즈닝 o -- test용
        subtask='-'
        input_template = f"""[Purchase History] : {example['historyList']}\n
        [Candidate List]: {example['candidates']}\n
        ***Instruction***
        - Based on the [Purchase History], use your logical reasoning process to identify the single most suitable item for this customer from the [Candidate List]. Then, include your reasoning inside the <think> your reasoning process </think> tag and the recommended item title inside the <item_nm> recommended item title </item_nm> tag. In addition, include the recommended item ID inside the <item_id> recommended item ID </item_id> tag.
        - Note that in the [Candidate List], each item consists of the following components:
title: item name\n - item_id: item ID\n - description: item description\n - details: item details.
        - When deriving the reasoning process, carefully examine the [Customer Purchase History], which includes a rating—one of Terrible, Bad, Okay, Good, or Excellent—for each purchased item, along with an associated review. Analyze both the positive and negative reviews thoroughly.

        Each sample must follow this structure:
        <think> your reasoning process </think> # reasoning process about the recommended item
        <item_nm> recommended item title </item_nm> # the recommended item title among the list of candidate items
        <item_id> recommended item ID </item_id> # # the recommended item ID among the list of candidate items"""
        
        if task == 'finetuning': # reasoning은 따로 없어도 됨.
            output_template = f"""<item_nm> {example['positive_item_title']} </item_nm> <item_id> {example['positive_item_title_id']} </item_id>"""

    elif case == 'case4': # 규격 x, 세일즈톡 x, 리즈닝 o -- test용
        subtask='meta'
        input_template = f"""[Item Title] : {example['title']}\n
        ***Instruction***
        - For the given [Item Title] in the {example['domain']} domain, please provide the corresponding item’s ID, description, and details.

        Each sample must follow this structure:
        <item_info> corresponding Item's ID, description, and details </item_info>"""
        
        if task == 'finetuning': # reasoning은 따로 없어도 됨.
            output_template = f"""<item_info> {example['details']} </item_info>"""
            
            
    else:
        raise ValueError(f"Unexpected value: {case}")
        

    
    if task == 'finetuning' and subtask!='meta':
    
        return {"prompt_type" : "recommendation", "product_type" : f"{domain}", "system_prompt": system_prompt, "input" : input_template, "output" : output_template, "output_id": example['output_id'], "positive_item_id": example['positive_item_id']}
    
    elif task == 'finetuning' and subtask=='meta':
        return {"prompt_type" : "recommendation", "product_type" : f"{domain}", "system_prompt": system_prompt_meta, "input" : input_template, "output" : output_template, "output_id": "-", "positive_item_id": "-"}        
    
    elif task == 'inference':
    
        return {"prompt_type" : "recommendation", "product_type" : f"{domain}", "system_prompt": system_prompt, "input" : input_template}
    # return {'my_text':prompt}
    
    