import os
import torch
from torch.fx.experimental.partitioner_utils import Device

from train import load_model, train_model, create_dataset_dataloader, create_model
from eval import evaluate_model
from train import TextProcessor
import predict
# 路径配置（使用绝对路径避免混乱）
AUDIO_DIR = "E:/pythonproject/smart_orderSystem/sampled_dataset"
CSV_PATH = "E:/pythonproject/smart_orderSystem/dataset.csv"
OUTPUT_MODEL_PATH = "transformer_model.pth"
OUTPUT_CSV_PATH = "result.csv"
# 超参数（集中管理，避免硬编码）
CONFIG = {
    "SAMPLE_RATE": 20200,
    "N_MELS": 80,
    "MAX_TEXT_LENGTH": 50,
    "BATCH_SIZE": 16,  # 增大批次大小提高稳定性
    "D_MODEL": 384,  # 增加模型维度
    "NHEAD": 8,  # 增加注意力头数
    "NUM_ENC_LAYERS": 6,  # 减少层数防止过拟合
    "NUM_DEC_LAYERS": 6,
    "DIM_FEEDFORWARD": 1024,  # 增大前馈网络维度
    "DROPOUT": 0.2,  # 增加dropout防止过拟合
    "LEARNING_RATE": 1e-5,  # 降低学习率
    "NUM_EPOCHS": 400,  # 合理训练轮数
    "DEVICE": torch.device("cuda" if torch.cuda.is_available() else "cpu")
}

if __name__ == "__main__":
    print(f"Using device: {CONFIG['DEVICE']}")
    text_processor = TextProcessor(CSV_PATH)  # 传递csv路径构建词表
    print(f"Vocab size: {text_processor.vocab_size}")

    # 传递所有数据相关参数
    dataset, dataloader = create_dataset_dataloader(
        CSV_PATH, AUDIO_DIR, CONFIG["BATCH_SIZE"],
        CONFIG["SAMPLE_RATE"], CONFIG["N_MELS"],
        text_processor
    )

    model = create_model(
        vocab_size=text_processor.vocab_size,
        n_mels=CONFIG["N_MELS"],
        d_model=CONFIG["D_MODEL"],
        nhead=CONFIG["NHEAD"],
        num_enc_layers=CONFIG["NUM_ENC_LAYERS"],
        num_dec_layers=CONFIG["NUM_DEC_LAYERS"],
        dim_feedforward=CONFIG["DIM_FEEDFORWARD"],
        dropout=CONFIG["DROPOUT"]
    ).to(CONFIG["DEVICE"])

    model = load_model(model, OUTPUT_MODEL_PATH)
    if not os.path.exists(OUTPUT_MODEL_PATH):
        train_model(
            model,
            CONFIG["NUM_EPOCHS"],
            dataloader,
            CONFIG["DEVICE"],
            text_processor,
            CONFIG["LEARNING_RATE"]
        )

    evaluate_model(model, dataloader, text_processor, CONFIG["DEVICE"])
    predict.predict_and_save_to_csv(model, AUDIO_DIR, CSV_PATH, text_processor, CONFIG["DEVICE"], OUTPUT_CSV_PATH)