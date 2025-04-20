import os
import numpy as np
import pandas as pd
import librosa
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import math
from torch.nn import MultiheadAttention
import jieba
import random
from collections import Counter
# 文本预处理（构建词表）



class TextProcessor:
    def __init__(self, csv_path):
        self.vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
        self.vocab_size = 4
        self.build_vocab(csv_path)

    def build_vocab(self, csv_path):
        df = pd.read_csv(csv_path)
        all_text = ' '.join(df['transcript'].tolist())  # 保持空格分隔，用于jieba分词
        tokens = jieba.lcut(all_text)  # 正确分词
        token_counts = Counter(tokens)
        # 过滤低频词（出现<2次的视为<unk>）
        filtered_tokens = [token for token, cnt in token_counts.items() if cnt >= 2]
        self.vocab.update({token: idx + 4 for idx, token in enumerate(sorted(filtered_tokens))})
        self.vocab_size = len(self.vocab)

    def text_to_ids(self, text):
        words = jieba.lcut(text)  # 预测时与训练时一致的分词方式
        return [self.vocab.get(word, self.vocab["<unk>"]) for word in words]

# 数据集与数据加载器
class AudioTextDataset(Dataset):
    def __init__(self, csv_path, audio_dir, sample_rate, n_mels):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.text_processor = TextProcessor(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        file_name = self.df.iloc[idx]['file_name']
        audio_path = os.path.join(self.audio_dir, file_name)
        audio, _ = librosa.load(audio_path, sr=self.sample_rate)

        # 数据增强：随机改变音高
        if random.random() < 0.5:
            audio = librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=random.randint(-3, 3))

        # 数据增强：随机改变速度
        if random.random() < 0.5:
            rate = random.uniform(0.8, 1.2)
            audio = librosa.effects.time_stretch(audio, rate=rate)

        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate, n_mels=self.n_mels, n_fft=512, hop_length=256
        )
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec = torch.from_numpy(mel_spec.T).float()

        text = self.df.iloc[idx]['transcript']
        text_ids = self.text_processor.text_to_ids(text)
        text_ids = [self.text_processor.vocab['<sos>']] + text_ids + [self.text_processor.vocab['<eos>']]
        text_ids = torch.tensor(text_ids, dtype=torch.long)

        return mel_spec, text_ids, file_name

def collate_fn(batch, text_processor):
    mel_specs, text_ids, file_names = zip(*batch)
    mel_specs = pad_sequence(mel_specs, batch_first=True)
    text_ids = pad_sequence(text_ids, batch_first=True, padding_value=text_processor.vocab['<pad>'])
    return mel_specs, text_ids, file_names

def create_dataset_dataloader(csv_path, audio_dir, batch_size, sample_rate, n_mels, text_processor):
    dataset = AudioTextDataset(csv_path, audio_dir, sample_rate, n_mels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda batch: collate_fn(batch, text_processor))
    return dataset, dataloader

# Transformer模型定义（完整实现）
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, is_causal=False, src_key_padding_mask=None):
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask,
                              is_causal=is_causal)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(torch.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False):
        tgt2 = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask,
                              is_causal=tgt_is_causal)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask,
                                   is_causal=memory_is_causal)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(torch.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, n_mels, d_model, nhead, num_enc_layers, num_dec_layers, dim_feedforward, dropout):
        super(TransformerModel, self).__init__()
        self.src_embedding = nn.Linear(n_mels, d_model)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.encoder_layer = EncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_enc_layers)
        self.decoder_layer = DecoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_dec_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def encode(self, src, src_mask):
        src = self.src_embedding(src)
        src = src.permute(1, 0, 2)
        src = self.pos_encoder(src)
        memory = self.encoder(src, src_mask)
        return memory

    def decode(self, tgt, memory, tgt_mask):
        tgt = self.tgt_embedding(tgt)
        tgt = tgt.permute(1, 0, 2)
        tgt = self.pos_encoder(tgt)
        output = self.decoder(tgt, memory, tgt_mask=tgt_mask)
        output = output.permute(1, 0, 2)
        return output

    def forward(self, mel_specs, text_ids, audio_mask, tgt_mask):
        memory = self.encode(mel_specs, audio_mask)
        output = self.decode(text_ids, memory, tgt_mask)
        output = self.fc_out(output)
        return output

def create_model(vocab_size, n_mels, d_model, nhead, num_enc_layers, num_dec_layers, dim_feedforward, dropout):
    return TransformerModel(vocab_size, n_mels, d_model, nhead, num_enc_layers, num_dec_layers, dim_feedforward, dropout)

# 训练配置
def get_optimizer(model, learning_rate):
    return torch.optim.Adam(model.parameters(), lr=learning_rate)

# 加载模型
def load_model(model, model_path):
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Model loaded from {model_path}")
    else:
        print(f"Model file {model_path} not found. Training a new model.")
    return model

# 训练循环
def train(model, dataloader, device, text_processor, optimizer, scheduler):
    criterion = nn.CrossEntropyLoss(ignore_index=text_processor.vocab['<pad>'])
    model.train()
    total_loss = 0
    for mel_specs, text_ids, _ in dataloader:
        mel_specs = mel_specs.to(device)
        text_ids = text_ids.to(device)

        audio_mask = None
        tgt_length = text_ids.size(1) - 1
        tgt_mask = torch.triu(torch.ones((tgt_length, tgt_length), dtype=torch.bool), diagonal=1).to(device)

        optimizer.zero_grad()
        output = model(mel_specs, text_ids[:, :-1], audio_mask, tgt_mask)
        loss = criterion(output.view(-1, output.size(-1)), text_ids[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()
    return total_loss / len(dataloader)

# 训练模型
def train_model(model, num_epochs, dataloader, device, text_processor, learning_rate):
    optimizer = get_optimizer(model, learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
    for epoch in range(1, num_epochs + 1):
        epoch_loss = train(model, dataloader, device, text_processor, optimizer, scheduler)
        print(f"Epoch {epoch}, Loss: {epoch_loss:.4f}")
    torch.save(model.state_dict(), "transformer_model.pth")
    print(f"Model saved to transformer_model.pth")
