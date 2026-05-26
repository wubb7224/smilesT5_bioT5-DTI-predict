import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1️⃣ 设置模型路径和 SMILES 文件路径
model_dir = './compoundT5'  # 请替换为你的模型路径
smiles_file_path = 'test.txt'  # 请替换为你的 SMILES 文件路径

# 2️⃣ 检查是否有可用的 GPU，如果有，则使用 GPU，否则使用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3️⃣ 加载 Tokenizer 和 Model
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)

# 将模型移动到 GPU（如果可用）
model.to(device)

# 4️⃣ 读取 SMILES 文件（假设每行一个 SMILES 字符串和对应的 ID）
smiles_df = pd.read_csv(smiles_file_path, sep='\t', header=None, names=["SMILES", "ID"])

# 5️⃣ 为每个 SMILES 字符串提取特征向量
def extract_features(smiles):
    # 将 SMILES 转换为模型输入格式
    inputs = tokenizer(smiles, return_tensors="pt", padding=True, truncation=True)

    # 将输入数据也移动到 GPU（如果可用）
    inputs = {key: value.to(device) for key, value in inputs.items()}

    # 获取模型输出（使用 T5 的编码器提取特征）
    with torch.no_grad():
        outputs = model.encoder(**inputs)  # 使用 T5 编码器部分

    # 使用 mean pooling 提取特征向量（取最后一层的隐藏状态并进行池化）
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()  # 将输出移动到 CPU 并转换为 numpy 数组

# 6️⃣ 提取每个 SMILES 字符串的特征
features = smiles_df['SMILES'].apply(extract_features)

# 7️⃣ 将特征向量转换为 DataFrame，并保存为 CSV 文件
feature_matrix = pd.DataFrame(features.tolist())

# 8️⃣ 将 SMILES 和 ID 一起保存到最终的 CSV 中
final_df = pd.concat([smiles_df['ID'], smiles_df['SMILES'], feature_matrix], axis=1)

# 保存结果为 CSV 文件
final_df.to_csv('test_compoundT5.csv', index=False)

print("特征提取完成，并保存为 'smiles_features_with_id.csv'")
