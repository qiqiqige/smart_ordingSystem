import os
import random
import shutil
import pandas as pd


def downsample_audio_and_annotations(train_txt_path, audio_dir, output_audio_dir, sampling_rate=0.001):
    # 读取训练标注文件
    with open(train_txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 计算需要采样的数量
    num_samples = int(len(lines) * sampling_rate)

    # 随机选择样本
    sampled_lines = random.sample(lines, num_samples)

    file_names = []
    transcripts = []

    # 创建输出音频文件夹（如果不存在）
    if not os.path.exists(output_audio_dir):
        os.makedirs(output_audio_dir)

    for line in sampled_lines:
        parts = line.strip().split()
        audio_file = parts[0]
        transcript = " ".join(parts[1:])

        # 构建带 .wav 扩展名的音频文件路径
        source_audio_path = os.path.join(audio_dir, audio_file + ".wav")

        # 检查文件是否存在
        if not os.path.exists(source_audio_path):
            print(f"文件 {source_audio_path} 不存在，跳过。")
            continue

        # 复制音频文件到输出文件夹
        target_audio_path = os.path.join(output_audio_dir, audio_file + ".wav")
        shutil.copy2(source_audio_path, target_audio_path)

        file_names.append(audio_file + ".wav")
        transcripts.append(transcript)

    return file_names, transcripts


# 使用示例
train_txt_path = 'E:/pythonproject/smart_orderSystem/dataset/train.txt'
audio_dir = 'E:/pythonproject/smart_orderSystem/dataset'
output_audio_dir = 'E:/pythonproject/smart_orderSystem/sampled_dataset'
file_names, transcripts = downsample_audio_and_annotations(train_txt_path, audio_dir, output_audio_dir)

# 保存为.csv文件
data = {'file_name': file_names, 'transcript': transcripts}
df = pd.DataFrame(data)
df.to_csv('dataset.csv', index=False)