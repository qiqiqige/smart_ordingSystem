import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
import pandas as pd
import logging
import os

# 忽略模型权重未初始化的警告
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)


# 定义数据集类
class TakeoutDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# 数据准备
def prepare_data(data_path, tokenizer, max_length):
    df = pd.read_csv(data_path)
    texts = df['transcript'].tolist()
    labels = df['label'].tolist()

    train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)

    train_dataset = TakeoutDataset(train_texts, train_labels, tokenizer, max_length)
    test_dataset = TakeoutDataset(test_texts, test_labels, tokenizer, max_length)

    return train_dataset, test_dataset


# 训练模型
def train_model(model, train_dataset, device, batch_size, epochs):
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in train_dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_dataloader)}')
    return model


# 评估模型
def evaluate_model(model, test_dataset, device, batch_size):
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for batch in test_dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=1)

            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)

    accuracy = correct_predictions / total_predictions
    print(f'Accuracy: {accuracy}')


# 主函数
def main():
    data_path = 'E:\pythonproject\smart_orderSystem\dataset.csv'  # 替换为你的数据文件路径
    max_length = 128
    batch_size = 16
    epochs = 3
    model_save_path = r'E:\pythonproject\smart_orderSystem\DOM\models'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        tokenizer = BertTokenizer.from_pretrained(model_save_path)
        model = BertForSequenceClassification.from_pretrained(model_save_path)
        print("成功加载模型和分词器。")
    except (OSError, ValueError):
        print("未找到保存的模型，开始训练新模型...")
        tokenizer = BertTokenizer.from_pretrained(r'E:\pythonproject\smart_orderSystem\DOM\bert-base-chinese')
        model = BertForSequenceClassification.from_pretrained(
            r'E:\pythonproject\smart_orderSystem\DOM\bert-base-chinese', num_labels=2)
        train_dataset, test_dataset = prepare_data(data_path, tokenizer, max_length)

        model = model.to(device)
        model = train_model(model, train_dataset, device, batch_size, epochs)
        evaluate_model(model, test_dataset, device, batch_size)


        tokenizer.save_pretrained(model_save_path)
        model.save_pretrained(model_save_path)
        print("模型和分词器已保存")

if __name__ == "__main__":
    main()