import torch
from torch import nn

def evaluate_model(model, dataloader, text_processor, device):
    model.eval()
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss(ignore_index=text_processor.vocab["<pad>"])
    with torch.no_grad():
        for mel_specs, text_ids, _ in dataloader:  # 假设返回 3 个元素，只使用前两个
            mel_specs = mel_specs.to(device)
            text_ids = text_ids.to(device)
            tgt_input = text_ids[:, :-1]  # 输入为target[:-1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_input.size(1)).to(device)
            audio_mask = None  # 添加 audio_mask 并设置为 None

            # 传入正确数量的参数
            output = model(mel_specs, tgt_input, audio_mask, tgt_mask)
            loss = criterion(output.view(-1, output.size(-1)), text_ids[:, 1:].reshape(-1))

            # 计算准确率（仅有效token）
            pred = output.argmax(dim=-1)
            for i in range(len(text_ids)):
                target = text_ids[i, 1:]
                valid_mask = target != text_processor.vocab["<pad>"]
                correct += (pred[i][valid_mask] == target[valid_mask]).sum().item()
                total += valid_mask.sum().item()

    accuracy = correct / total if total != 0 else 0
    print(f"Model Accuracy: {accuracy:.4f} | Loss: {loss.item():.4f}")