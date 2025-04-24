import numpy as np
import os
from ASR.predict import load_saved_model, predict_audio_directory
from QUE.query import read_menu, calculate_menu_embeddings, query_rewriting
import re

def main():
    # 加载模型
    model = load_saved_model()
    # 音频目录
    audio_directory = 'E:\pythonproject\smart_orderSystem\A_audio'
    # 菜单文件路径
    menu_csv_file = 'E:\pythonproject\smart_orderSystem\QUE\menu.csv'
    # 输出文件路径
    output_file = 'output.txt'
    # 词向量文件路径
    embeddings_file = 'E:\pythonproject\smart_orderSystem\QUE\menu_embeddings.npy'
    # A.txt 文件路径
    a_txt_file = 'E:\pythonproject\smart_orderSystem\A.txt'

    # 检查 A.txt 文件是否为空
    if not os.path.exists(a_txt_file) or os.path.getsize(a_txt_file) == 0:
        print(f"{a_txt_file} 文件为空或不存在。")
        return

    with open(a_txt_file, 'r', encoding='utf-8') as f:
        ids_in_order = [line.strip() for line in f if line.strip()]

    menu_items = read_menu(menu_csv_file)
    print("Menu reading completed.")

    if os.path.exists(embeddings_file):
        menu_embeddings = np.load(embeddings_file)
    else:
        menu_embeddings = calculate_menu_embeddings(menu_items)
        print("Saving menu embeddings")
        np.save(embeddings_file, menu_embeddings)

    # 检查音频目录是否为空
    if not os.path.exists(audio_directory) or len(os.listdir(audio_directory)) == 0:
        print(f"{audio_directory} 目录为空或不存在。")
        return

    predictions = predict_audio_directory(model, audio_directory)
    prediction_dict = {os.path.splitext(pred[0])[0]: pred for pred in predictions}

    results = []
    for file_id in ids_in_order:
        if file_id in prediction_dict:
            _, transcript, label = prediction_dict[file_id]
            # 去除语音文本中的换行符和制表符，并限制长度
            transcript = re.sub(r'[\n\t]', '', transcript)[:200]
            if label == 1:
                best_menu_item = query_rewriting(transcript, menu_items, menu_embeddings)
                food_candidate = best_menu_item
            else:
                food_candidate = ""

            results.append({
                'uuid': file_id,
                'speech': transcript,
                'label': label,
                'food': food_candidate
            })

    # 检查结果是否为空
    if len(results) == 0:
        print("处理结果为空，请检查输入数据。")
        return

    # 保存最终结果到 TXT 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            line = f"{result['uuid']}\t{result['speech']}\t{result['label']}\t{result['food']}\n"
            f.write(line)
    print(f"最终结果已保存到 {output_file} 文件。")

if __name__ == "__main__":
    main()