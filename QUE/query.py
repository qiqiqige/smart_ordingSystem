import csv
import torch
from transformers import BertTokenizer, BertModel
import numpy as np
from tqdm import tqdm
import os

# 加载 BERT 模型和分词器
tokenizer = BertTokenizer.from_pretrained('E:\pythonproject\smart_orderSystem\DOM/bert-base-chinese')
model = BertModel.from_pretrained('E:\pythonproject\smart_orderSystem\DOM/bert-base-chinese')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# 读取菜单 csv 文件，返回菜品名称列表
def read_menu(csv_file):
    menu_items = []
    with open(csv_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        for row in reader:
            menu_items.append(row[0])
    return menu_items

# 预计算菜单菜品的词向量
def precompute_menu_embeddings(menu_items):
    menu_embeddings = []
    for menu_item in tqdm(menu_items, desc="Precomputing menu embeddings"):
        menu_tokens = tokenizer.encode(menu_item, return_tensors='pt').to(device)
        with torch.no_grad():
            menu_outputs = model(menu_tokens)
        menu_embedding = menu_outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        menu_embeddings.append(menu_embedding.flatten())
    return np.array(menu_embeddings)

# 计算输入文本与所有菜单菜品的相似度
def calculate_similarities(input_text, menu_embeddings):
    input_tokens = tokenizer.encode(input_text, return_tensors='pt').to(device)
    with torch.no_grad():
        input_outputs = model(input_tokens)
    input_embedding = input_outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
    similarities = np.dot(menu_embeddings, input_embedding) / (np.linalg.norm(menu_embeddings, axis=1) * np.linalg.norm(input_embedding))
    return similarities

# 进行查询改写，返回得分最高的菜品名称
def query_rewriting(input_text, menu_items, menu_embeddings):
    similarities = calculate_similarities(input_text, menu_embeddings)
    best_index = np.argmax(similarities)
    return menu_items[best_index]

# 处理数据文件，根据 label 输出相应结果并保存到新的 csv 文件
def process_data(data_file, menu_items, menu_embeddings, output_file):
    results = []
    with open(data_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        total_rows = sum(1 for _ in file)  # 计算总行数
        file.seek(0)  # 将文件指针重置到文件开头
        reader = csv.DictReader(file)  # 重新初始化读取器
        for row in tqdm(reader, total=total_rows, desc="Processing data"):
            file_name = row['audio_file_name']
            transcript = row['transcription']
            label = int(row['intent_label'])

            if label == 1:
                best_menu_item = query_rewriting(transcript, menu_items, menu_embeddings)
                food_candidate = best_menu_item
            else:
                food_candidate = ""

            results.append({
                'audio_file_name': file_name,
                'transcription': transcript,
                'intent_label': label,
                'Food_candidate': food_candidate
            })

    with open(output_file, 'w', newline='', encoding='utf-8') as out_file:
        fieldnames = ['audio_file_name', 'transcription', 'intent_label', 'Food_candidate']
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

# 主函数
def main():
    menu_csv_file = 'menu.csv'
    data_file = 'E:\pythonproject\smart_orderSystem\ASR\prediction_results.csv'  # 替换为实际的数据 csv 文件路径
    output_file = '../output.csv'
    embeddings_file = 'menu_embeddings.npy'

    # 读取菜单
    print("Reading menu...")
    menu_items = read_menu(menu_csv_file)
    print("Menu reading completed.")

    # 检查词向量文件是否存在
    if os.path.exists(embeddings_file):
        print("Loading precomputed menu embeddings...")
        menu_embeddings = np.load(embeddings_file)
    else:
        print("Precomputing menu embeddings...")
        menu_embeddings = precompute_menu_embeddings(menu_items)
        print("Saving menu embeddings...")
        np.save(embeddings_file, menu_embeddings)

    # 处理数据文件
    print("Processing data file...")
    process_data(data_file, menu_items, menu_embeddings, output_file)

    print(f"处理结果已保存到 {output_file} 文件。")

if __name__ == "__main__":
    main()