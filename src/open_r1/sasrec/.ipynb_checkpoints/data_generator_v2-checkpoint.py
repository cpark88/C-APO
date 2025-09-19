# -*- coding:utf-8 -*-
# __author__ = Chung Park
# __date__ = 2024/3/2 

# from skt.gcp import get_bigquery_client, bq_insert_overwrite, get_max_part, bq_to_df, bq_to_pandas, pandas_to_bq_table, load_query_result_to_table, PROJECT_ID
from aladin import bigquery

import argparse
import json
import pickle
import numpy as np
import pandas as pd
import re
import os
import datetime



def make_json(seq: str, answer_len: int, length: int, next_token: str, data_type: str) -> str :
    
    if data_type == 'input':
        text_ = seq.split(next_token)[-answer_len-length : -answer_len]
    elif data_type == 'output':
        text_ = seq.split(next_token)[-answer_len:]
    else:
        raise ValueError("data_type should be either 'input' or 'output', but got {}".format(data_type))     
    
    text = ""
    text += next_token.join(text_)
    
    return text

def data_generator():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_num", default=10000, type=int)   
    # parser.add_argument('--answer_len', default=30, type=int)
    parser.add_argument('--min_len', default=100, type=int)
    parser.add_argument('--max_len', default=256, type=int)
    parser.add_argument('--default_next_token', default="<|n|>", type=str)
    parser.add_argument('--default_query_token', default="<q>", type=str)
    parser.add_argument('--data_name', default='skt', type=str)
    parser.add_argument('--data_path', default='one_model_sequence.json', type=str)
    args = parser.parse_args()


    # bq = get_bigquery_client()
    conn = bigquery.connect()
    print('Start downloading...')
    # item_sample=bq_to_pandas(query)
    # item_sample=bigquery.table_to_dataframe(conn,'x1112020','svc_amazon_log_20231201_llm')
    
    
    
    if args.data_name=='skt':
        fixed_date=datetime.date(2024, 5, 5)
        item_sample=bigquery.table_to_dataframe(conn,'adot_reco','onemodelV3_train_instruct_input_stratified_prd')
        item_sample = item_sample[item_sample['dt']==fixed_date].reset_index(drop=True)
    else: # amazon
        item_sample=bigquery.table_to_dataframe(conn,'x1112020','svc_amazon_log_20231201_llm_v3_2')
        item_sample = item_sample[['svc_mgmt_num','item_num','item_id']]
        item_sample.columns=['svc_mgmt_num','item','item_id']
        item_sample['mno_profile_feature'] = 'null'
        item_sample['adot_profile_feature'] = 'null'
        item_sample['items_len'] = item_sample.apply(lambda x: len(x['item'].split(args.default_next_token)), axis=1)
        # item_sample=item_sample.iloc[:500]#test
    
    item_sample['mno_profile_feature'] = item_sample['mno_profile_feature'].apply(lambda x: 'null' if x is None else x)
    item_sample['adot_profile_feature'] = item_sample['adot_profile_feature'].apply(lambda x: 'null' if x is None else x)
    print('Success!')
    # item_sample['seq_len'] = item_sample.apply(lambda x: len(x['item_num'].split(args.default_next_token)), axis=1)
    
    final = item_sample[item_sample['items_len'].astype(int) >= (args.min_len)].reset_index(drop=True)
    final = final.dropna().reset_index(drop=True)
    
    if args.data_name=='skt':
        final['instruction'] = final['topic_name'].apply(lambda x: f"""This user is interested in {x}. Then, what is the related user behavior sequences?""")
    else:
        final['instruction'] = f"""please predict the next behavior sequences based on the following behavior or purchase history."""
        
    final['input'] = final['mno_profile_feature'] + ',' + final['adot_profile_feature']


    
    final['seq_len'] = final.apply(lambda x: len(x['item'].split(args.default_next_token)), axis=1)
    final = final[final['seq_len'].astype(int) >= (args.min_len)].reset_index(drop=True)
    print("0.99 percentile of length is",final['seq_len'].quantile(0.99),'!')
    final=final[final['seq_len']<=final['seq_len'].quantile(0.99)].reset_index(drop=True)
    ##
    
    final['output'] = final.apply(lambda x: make_json(seq=x['item'], answer_len=args.max_len, length=None, next_token=args.default_next_token, data_type="output"), axis=1)
    
    final['item_id'] = final['item_id'].apply(lambda x: x.replace(args.default_next_token,','))
    final['output_id'] = final.apply(lambda x: make_json(seq=x['item_id'], answer_len=args.max_len, length=None, next_token=',', data_type="output"), axis=1) # id should fix the default_next_token as comma
    
    input_max_len = final['seq_len'].max()
    
    assert final['output'].apply(lambda x: len(x.split(args.default_next_token))).mean() == final['output_id'].apply(lambda x: len(x.split(','))).mean()
    
    json_file = final[['svc_mgmt_num','instruction', 'input', 'output', 'output_id']]
    
    if not os.path.exists('./input_data'):
        os.makedirs('./input_data')

    json_file.to_json(f'input_data/{args.data_name}_{args.data_path}', force_ascii=False, orient="records")
    
    print("Complete saving log seqeunce!")
    
if __name__ == "__main__":
    data_generator()