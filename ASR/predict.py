import librosa
from transformers import WhisperProcessor, BertTokenizer, BertForSequenceClassification, WhisperForConditionalGeneration
import torch
import pandas as pd
import os
from ASR.train.encoder import load_encoder
from ASR.train.decoder import load_decoder
from ASR.train.forward_generate import forward_decoder
from tqdm import tqdm  # 导入tqdm库

# 本地模型路径
LOCAL_WHISPER_MODEL_PATH = 'E:\pythonproject\smart_orderSystem\ASR\whisper-small'
LOCAL_BERT_MODEL_PATH = 'E:\pythonproject\smart_orderSystem\DOM\models'

#whisper
whisper_processor = WhisperProcessor.from_pretrained(LOCAL_WHISPER_MODEL_PATH,
                                                     language='Chinese',
                                                     task='transcribe')

#bert
bert_tokenizer = BertTokenizer.from_pretrained(LOCAL_BERT_MODEL_PATH)
bert_model = BertForSequenceClassification.from_pretrained(LOCAL_BERT_MODEL_PATH)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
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


#加载模型
def load_saved_model():
    model = Model()
    model_save_path = 'E:\pythonproject\smart_orderSystem\ASR/train/trained_model.pth'
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
        model.to(device)
        print("Model loaded")
    else:
        print("No saved model found.")
    return model


@torch.no_grad()
def generate(model,speech):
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

    transcription = whisper_processor.decode(generate)
    # 去除特殊标记
    special_tokens = ['<|startoftranscript|>', '<|en|>', '<|transcribe|>', '<|notimestamps|>', '<|endoftext|>','<|zh|>','<|translate|>']
    for token in special_tokens:
        transcription = transcription.replace(token, '')

    return transcription


#单条预测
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


def predict_audio_directory(model,audio_dir):
    results = []
    max_length = 128
    audio_files = [file_name for file_name in os.listdir(audio_dir) if file_name.endswith(('.wav', '.mp3'))]
    #进度显示
    for file_name in tqdm(audio_files, desc="Processing audio files"):
        audio_path = os.path.join(audio_dir, file_name)
        audio, _ = librosa.load(audio_path, sr=16000)
        speech_features = whisper_processor.feature_extractor(audio, sampling_rate=16000,
                                                              return_tensors='pt').input_features.squeeze()
        transcription = generate(model,speech_features)
        while transcription and transcription[-1] in ['0', '1']:
            transcription = transcription[:-1]
        intent = predict_intent(bert_model, [transcription], bert_tokenizer, max_length, device)[0]
        results.append([file_name, transcription, intent])
    return results


