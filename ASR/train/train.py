import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from encoder import load_encoder
from decoder import load_decoder
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm  # 用于显示进度条

LOCAL_MODEL_PATH = '../whisper-small'
processor = WhisperProcessor.from_pretrained(LOCAL_MODEL_PATH,
                                             language='Chinese',
                                             task='transcribe')

# 检查 GPU 是否可用
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cpu':
    print("Warning: No GPU found, training will be on CPU.")

class Dataset(Dataset):
    def __init__(self, csv_path, audio_dir, split='train'):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        self.split = split
        self.processor = WhisperProcessor.from_pretrained(LOCAL_MODEL_PATH, language='Chinese', task='transcribe')
        if split == 'train':
            self.data = self.df.iloc[:int(0.9 * len(self.df))]
        else:
            self.data = self.df.iloc[int(0.9 * len(self.df)):]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        file_name = row['file_name']
        transcript = row['transcript']


        audio_path = os.path.join(self.audio_dir, file_name)


        if not os.path.exists(audio_path):
            print(f"文件 {audio_path} 不存在，跳过该样本。")
            return None


        audio, _ = librosa.load(audio_path, sr=16000)

        # 文本预处理
        text_ids = self.processor.tokenizer(transcript, return_tensors='pt').input_ids.squeeze()
        # 语音特征提取
        speech_features = self.processor.feature_extractor(audio, sampling_rate=16000,
                                                           return_tensors='pt').input_features.squeeze()

        return {
            'speech': speech_features,
            'text': text_ids,
            'file_name': file_name
        }

# 数据加载器
def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    speeches = [item['speech'] for item in batch]
    texts = [item['text'] for item in batch]

    # 语音特征 padding（维度：batch_size x time_steps x n_mels）
    speech_padded = torch.nn.utils.rnn.pad_sequence(speeches, batch_first=True)

    # 文本 padding（维度：batch_size x seq_length）
    text_padded = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True,
                                                  padding_value=processor.tokenizer.pad_token_id)

    return {
        'speech': speech_padded.to(device),
        'text': text_padded.to(device)
    }

# 配置参数
CSV_PATH = "E:/pythonproject/smart_orderSystem/dataset.csv"
AUDIO_DIR = "E:/pythonproject/smart_orderSystem/sampled_dataset/"
BATCH_SIZE = 4
NUM_EPOCHS = 3

# 初始化数据集
dataset = Dataset(CSV_PATH, AUDIO_DIR, split='train')
loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, shuffle=True, drop_last=True)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        pretrained = WhisperForConditionalGeneration.from_pretrained(LOCAL_MODEL_PATH)

        self.encoder = load_encoder(pretrained.model.encoder)
        self.decoder = load_decoder(pretrained.model.decoder)

        self.fc_out = torch.nn.Linear(768, 51865, bias=False)
        self.fc_out.load_state_dict(pretrained.proj_out.state_dict())
        self.to(device)

    def forward(self, speech, text):
        text = torch.cat([text[:, :1], text], dim=1)[:, :-1]

        kv = self.encoder(speech)
        out = self.decoder(x=text, kv=kv)

        return self.fc_out(out)



def train():
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()

    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        num_batches = len(loader)
        progress_bar = tqdm(enumerate(loader), total=num_batches, desc=f'Epoch {epoch + 1}/{NUM_EPOCHS}')

        for i, data in progress_bar:
            if data is None:
                continue
            out = model(**data)

            loss = loss_fn(out.flatten(end_dim=-2), data['text'].flatten()) / 4
            loss.backward()
            if (i + 1) % 4 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                model.zero_grad()
                optimizer.zero_grad()
            total_loss += loss.item()
            progress_bar.set_postfix({'Loss': loss.item()})

        average_loss = total_loss / num_batches
        print(f'Epoch {epoch + 1}/{NUM_EPOCHS}, Average Loss: {average_loss:.4f}')

    model_save_path = 'trained_model.pth'
    torch.save(model.state_dict(), model_save_path)
    print("Model saved")

# 加载模型函数
def load_saved_model():
    model = Model()
    model_save_path = 'trained_model.pth'
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
        model.to(device)
        print("Model loaded")
    else:
        print("No saved model")
        train()
    return model

model = load_saved_model()

