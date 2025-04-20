import torch
import os
import pandas as pd
import librosa
import numpy as np
from train import TextProcessor

def evaluate_model(model, dataloader, text_processor, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for mel_specs, text_ids, _ in dataloader:
            mel_specs = mel_specs.to(device)
            text_ids = text_ids.to(device)

            audio_mask = None
            tgt_length = text_ids.size(1) - 1
            tgt_mask = torch.triu(torch.ones((tgt_length, tgt_length), dtype=torch.bool), diagonal=1).to(device)

            output = model(mel_specs, text_ids[:, :-1], audio_mask, tgt_mask)
            predicted = torch.argmax(output, dim=-1)

            for i in range(len(text_ids)):
                target = text_ids[i, 1:]
                pred = predicted[i]
                valid_length = (target != text_processor.vocab['<pad>']).sum().item()
                correct += (pred[:valid_length] == target[:valid_length]).sum().item()
                total += valid_length

    if total == 0:
        accuracy = 0
    else:
        accuracy = correct / total
    print(f"Model accuracy: {accuracy:.4f}")


def predict_single(model, mel_spec, text_processor, device, max_length=50, temperature=0.7):
    model.eval()
    with torch.no_grad():
        mel_spec = mel_spec.unsqueeze(0).to(device)
        tgt = torch.tensor([[text_processor.vocab['<sos>']]], dtype=torch.long).to(device)
        output = []

        for _ in range(max_length):
            tgt_length = tgt.size(1)
            tgt_mask = torch.triu(torch.ones((tgt_length, tgt_length), dtype=torch.bool), diagonal=1).to(device)
            memory = model.encode(mel_spec, None)
            out = model.decode(tgt, memory, tgt_mask)
            logits = model.fc_out(out[:, -1, :]) / temperature  # 温度采样软化输出分布
            probs = torch.softmax(logits, dim=-1)
            pred_token = torch.multinomial(probs, num_samples=1).item()  # 多项式采样而非贪心

            output.append(pred_token)
            tgt = torch.cat([tgt, torch.tensor([[pred_token]], dtype=torch.long).to(device)], dim=1)

            if pred_token == text_processor.vocab['<eos>']:  # 正确识别终止符
                break

        return text_processor.ids_to_text(output)

def predict_and_save_to_csv(model, audio_dir, csv_path, text_processor, device, output_csv_path):
    df = pd.read_csv(csv_path)
    file_names = df['file_name'].tolist()
    predictions = []
    for file_name in file_names:
        audio_path = os.path.join(audio_dir, file_name)
        audio, _ = librosa.load(audio_path, sr=20200)
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=20200, n_mels=80, n_fft=512, hop_length=256
        )
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec = torch.from_numpy(mel_spec.T).float()
        pred_text = predict_single(model, mel_spec, text_processor, device)
        predictions.append(pred_text)

    result_df = pd.DataFrame({
        'file_name': file_names,
        'prediction': predictions
    })
    result_df.to_csv(output_csv_path, index=False)
    print(f"Predictions saved to {output_csv_path}")