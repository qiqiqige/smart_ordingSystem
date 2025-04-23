import librosa
from transformers import WhisperProcessor, BertTokenizer, BertForSequenceClassification, WhisperForConditionalGeneration
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from tqdm import tqdm
from ASR.train.encoder import load_encoder
from ASR.train.decoder import load_decoder
from ASR.train.forward_generate import forward_decoder

# 本地模型路径
LOCAL_WHISPER_MODEL_PATH = 'E:\pythonproject\smart_orderSystem\ASR\whisper-small'
LOCAL_BERT_MODEL_PATH = 'E:\pythonproject\smart_orderSystem\DOM\models'

# 加载 Whisper 相关模型和处理器
whisper_processor = WhisperProcessor.from_pretrained(LOCAL_WHISPER_MODEL_PATH,
                                                     language='Chinese',
                                                     task='transcribe')

# 加载 BERT 相关模型和分词器
bert_tokenizer = BertTokenizer.from_pretrained(LOCAL_BERT_MODEL_PATH)
bert_model = BertForSequenceClassification.from_pretrained(LOCAL_BERT_MODEL_PATH)

# 检查 GPU 是否可用
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cpu':
    print("Warning: No GPU found, prediction will be on CPU.")

# 将模型移动到 GPU
bert_model.to(device)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        pretrained = WhisperForConditionalGeneration.from_pretrained(LOCAL_WHISPER_MODEL_PATH)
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


# 加载模型函数
def load_saved_model():
    model = Model()
    model_save_path = 'train/trained_model.pth'
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
        model.to(device)
        print(f"Model loaded from {model_save_path}")
    else:
        print("No saved model found.")
    return model


model = load_saved_model()


@torch.no_grad()
def generate(speech):
    text = torch.LongTensor([[50258]]).to(device)
    cache_kv = None
    kv = model.encoder(speech.unsqueeze(0).to(device))
    generate = [text.item()]

    for _ in range(100):
        text, cache_kv = forward_decoder(model.decoder,
                                         x=text,
                                         kv=kv,
                                         cache_kv=cache_kv)

        text = model.fc_out(text).argmax(dim=2)
        generate.append(text.item())

        if text.item() == 50257:
            break

    # 解码生成的文本
    transcription = whisper_processor.decode(generate)

    # 去除特殊标记
    special_tokens = ['<|startoftranscript|>', '<|en|>', '<|transcribe|>', '<|notimestamps|>', '<|endoftext|>','<|zh|>','<|translate|>']
    for token in special_tokens:
        transcription = transcription.replace(token, '')

    return transcription


# 预测功能
def predict_intent(model, texts, tokenizer, max_length, device):
    model.eval()
    predictions = []
    for text in texts:
        encoding = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            prediction = torch.argmax(logits, dim=1).item()
            predictions.append(prediction)
    return predictions


def predict_audio_directory(audio_dir):
    results = []
    max_length = 128
    for file_name in os.listdir(audio_dir):
        if file_name.endswith(('.wav', '.mp3')):
            audio_path = os.path.join(audio_dir, file_name)
            audio, _ = librosa.load(audio_path, sr=16000)
            speech_features = whisper_processor.feature_extractor(audio, sampling_rate=16000,
                                                                  return_tensors='pt').input_features.squeeze()
            transcription = generate(speech_features)
            # 去除末尾的 0 和 1
            while transcription and transcription[-1] in ['0', '1']:
                transcription = transcription[:-1]
            intent = predict_intent(bert_model, [transcription], bert_tokenizer, max_length, device)[0]
            results.append([file_name, transcription, intent])
    return results


def save_results_to_csv(results, csv_path):
    df = pd.DataFrame(results, columns=['audio_file_name', 'transcription', 'intent_label'])
    df.to_csv(csv_path, index=False)
    print(f"预测结果已保存到 {csv_path} 文件。")


if __name__ == "__main__":
    audio_directory = 'E:\pythonproject\smart_orderSystem\A_audio'  # 替换为你需要预测的音频目录
    result_csv_path = 'prediction_results.csv'
    predictions = predict_audio_directory(audio_directory)
    save_results_to_csv(predictions, result_csv_path)