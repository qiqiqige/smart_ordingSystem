# 智能语音点餐系统

这是一个智能语音点餐系统，结合了语音识别（ASR）、菜单查询（QUE）和外卖分类（DOM）模块，能够实现从语音输入到菜品识别与推荐的完整流程。

## 功能模块

- **ASR (语音识别)**: 包括训练和预测模块，用于将用户的语音转换为文本，并进行意图识别。
- **QUE (菜单查询)**: 提供菜单读取、语义匹配和查询重写功能，帮助用户找到合适的菜品。
- **DOM (外卖分类)**: 使用深度学习模型对用户的文本输入进行分类，判断是否为外卖订单。

## 目录结构

```
├── ASR
│   ├── predict.py                  # 语音识别预测脚本
│   ├── prediction_results.csv      # 预测结果文件
│   └── train                       # ASR模型训练模块
│       ├── decoder.py              # 解码器模块
│       ├── encoder.py              # 编码器模块
│       ├── forward_generate.py     # 前向传播函数
│       └── train.py                # 训练脚本
├── DOM
│   └── takeout_classification.py   # 外卖分类模型训练与评估脚本
├── QUE
│   └── query.py                    # 菜单查询与语义匹配脚本
└── main.py                         # 主程序入口
```

## 使用方法

1. **准备环境**  
   确保安装了以下依赖库（根据代码推测）：
   - PyTorch
   - Transformers
   - Datasets
   - Pandas
   - Torchvision（如涉及语音处理）

2. **训练模型**
   - 运行 `ASR/train/train.py` 训练语音识别模型。
   - 运行 `DOM/takeout_classification.py` 训练外卖分类模型。

3. **语音识别与预测**
   - 使用 `ASR/predict.py` 对音频文件进行语音识别。
   - 使用 `main.py` 整合所有模块，运行完整的语音点餐流程。

4. **菜单查询**
   - 使用 `QUE/query.py` 进行菜单语义匹配和查询重写。

## 示例命令

```bash
# 运行主程序
python main.py

# 训练语音识别模型
python ASR/train/train.py

# 训练外卖分类模型
python DOM/takeout_classification.py

# 语音识别预测
python ASR/predict.py --audio_dir ./audio_samples
```

## 注意事项

- 音频文件需符合模型输入格式（如采样率、声道等）。
- 菜单文件 `menu.csv` 需放置在合适路径下，并确保格式正确。
- 模型权重默认保存在指定目录，可根据需要修改路径。

## 开源许可

该项目未明确指定开源许可证，请在使用前确认作者授权方式。