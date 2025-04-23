import csv
import json
from typing import List, Dict


def convert_to_json(input_file: str, output_file: str) -> None:
    results: List[Dict] = []
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        # 跳过标题行
        header = next(reader)
        for row in reader:
            # 处理每行数据，假设每行以逗号分隔，最后一列包含食物候选和分类
            # 处理可能的制表符分隔
            file_name, transcript, label, food_candidate = row[:4]  # 假设前四列为所需字段
            # 清洗Food_candidate：取第一个制表符前的内容
            food = food_candidate.split('\t')[0].strip() if food_candidate else ''
            # 判断是否有明确点餐意图：检查转录文本是否包含点餐关键词或label为1
            call_elm = '来份' in transcript or '要碗' in transcript or '点个' in transcript or label == '1'
            results.append({
                "Call_elm": call_elm,
                "Food_candidate": food if call_elm else ""
            })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    input_txt = 'E:\pythonproject\smart_orderSystem\output.csv'  # 输入txt文件路径
    output_json = 'output.json'  # 输出json文件路径
    convert_to_json(input_txt, output_json)
    print(f"转换完成，结果已保存到 {output_json}")