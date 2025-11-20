import pandas as pd
import os

parquet_path ="/data/zhanpeng/weight/hub/datasets--RunsenXu--MMSI-Bench/snapshots/ec7c92bfaf7728fcca1d61e3e224e190af309436/MMSI_Bench.parquet"
df = pd.read_parquet(parquet_path)

output_dir = './images'
os.makedirs(output_dir, exist_ok=True)

for idx, row in df.iterrows():
    id_val = row['id']
    images = row['images']  
    question_type = row['question_type']
    question = row['question']
    answer = row['answer']
    thought = row['thought']

    if question_type != "MSR":
        continue

    print(f"question_type: {question_type}")
    print(f"question: {question}")
    print(f"answer: {answer}")
    break
