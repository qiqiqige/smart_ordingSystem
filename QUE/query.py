import csv
import torch
from transformers import BertTokenizer, BertModel
import numpy as np
from tqdm import tqdm
import os


tokenizer = BertTokenizer.from_pretrained('E:\pythonproject\smart_orderSystem\DOM/bert-base-chinese')
model = BertModel.from_pretrained('E:\pythonproject\smart_orderSystem\DOM/bert-base-chinese')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

def read_menu(csv_file):
    menu_items = []
    with open(csv_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        for row in reader:
            menu_items.append(row[0])
    return menu_items
#计算词向量
def calculate_menu_embeddings(menu_items):
    menu_embeddings = []
    for menu_item in tqdm(menu_items, desc="Precomputing menu embeddings"):
        menu_tokens = tokenizer.encode(menu_item, return_tensors='pt').to(device)
        with torch.no_grad():
            menu_outputs = model(menu_tokens)
        menu_embedding = menu_outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        menu_embeddings.append(menu_embedding.flatten())
    return np.array(menu_embeddings)

#计算相似度
def calculate_similarities(input_text, menu_embeddings):
    input_tokens = tokenizer.encode(input_text, return_tensors='pt').to(device)
    with torch.no_grad():
        input_outputs = model(input_tokens)
    input_embedding = input_outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
    similarities = np.dot(menu_embeddings, input_embedding) / (np.linalg.norm(menu_embeddings, axis=1) * np.linalg.norm(input_embedding))
    return similarities

#返回得分最高的菜品名称
def query_rewriting(input_text, menu_items, menu_embeddings):
    similarities = calculate_similarities(input_text, menu_embeddings)
    best_index = np.argmax(similarities)
    return menu_items[best_index]

# 处理数据文件，根据 label 输出相应结果并保存到新的 csv 文件
def process_data(data_file, menu_items, menu_embeddings, output_file):
    results = []
    with open(data_file, 'r', encoding='utf-8') as file:
        total_rows = sum(1 for _ in file)
        file.seek(0)  #
        reader = csv.DictReader(file)
        for row in tqdm(reader, total=total_rows, desc="Processing data"):
            file_name = row['uuid']
            transcript = row['speech']
            label = int(row['label'])

            if label == 1:
                best_menu_item = query_rewriting(transcript, menu_items, menu_embeddings)
                food_candidate = best_menu_item
            else:
                food_candidate = ""

            results.append({
                'uuid': file_name,
                'speech': transcript,
                'label': label,
                'food': food_candidate
            })

    with open(output_file, 'w', newline='', encoding='utf-8') as out_file:
        fieldnames = ['uuid', 'speech', 'label', 'food']
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

