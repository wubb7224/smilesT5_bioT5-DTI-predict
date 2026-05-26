# DTI-Predictor Web

这是一个药物-靶点相互作用预测网页系统模板，支持：

- 单条输入：Drug SMILES + Target Protein Sequence，输出 0/1 标签和预测概率。
- CSV 批量输入：上传包含 `SMILES`、`Protein` 两列的 CSV，输出带预测结果的新 CSV。

## 1. 文件放置位置

项目目录如下：

```text
DTI_Web_Predictor/
├── app.py
├── predictor_core.py
├── config.py
├── requirements.txt
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── example_template.csv
├── models/
│   ├── classifiers/
│   │   ├── best_model_xgb.pkl          ← 放这里
│   │   ├── best_model_lgb.pkl          ← 放这里
│   │   └── ensemble_config.pkl         ← 放这里，可选
│   └── feature_extractors/
│       ├── smilesT5/                   ← 放完整 SMILES-T5 模型文件夹内容
│       └── bioT5plus/                  ← 放完整 BioT5+ 模型文件夹内容
└── outputs/                            ← 批量预测结果自动生成在这里
```

## 2. 你的文件应该放哪里

### 分类器文件
把你训练得到的三个文件放到：

```text
models/classifiers/
```

需要的文件名建议保持为：

```text
best_model_xgb.pkl
best_model_lgb.pkl
ensemble_config.pkl
```

如果没有 `ensemble_config.pkl`，系统会默认使用：

```text
XGBoost 权重 = 0.62
LightGBM 权重 = 0.38
分类阈值 = 0.39
```

### SMILES-T5 文件
把完整的 SMILES-T5 HuggingFace 模型文件夹内容放到：

```text
models/feature_extractors/smilesT5/
```

里面通常应包含：

```text
config.json
tokenizer.json 或 tokenizer.model
special_tokens_map.json
tokenizer_config.json
pytorch_model.bin 或 model.safetensors
```

### BioT5+ 文件
把完整的 BioT5+ HuggingFace 模型文件夹内容放到：

```text
models/feature_extractors/bioT5plus/
```

里面同样应包含模型配置、分词器和权重文件。

## 3. 安装依赖

建议在新环境中运行：

```bash
pip install -r requirements.txt
```

如果你使用 GPU，请按你的 CUDA 版本安装对应的 PyTorch。

## 4. 启动网页

Windows：

```bash
python app.py
```

或双击：

```text
run.bat
```

Linux / macOS：

```bash
bash run.sh
```

启动后打开浏览器访问：

```text
http://127.0.0.1:5000
```

## 5. CSV 输入格式

CSV 文件至少包含两列：

```csv
SMILES,Protein
CC(=O)OC1=CC=CC=C1C(=O)O,MKTIIALSYIFCLVFADYKDDDDKGLVPRGSHMSRQLERLGLEEVQAPILSRGDQRG
```

批量预测输出会新增：

```text
P_XGBoost
P_LightGBM
P_Ensemble
Pred_Label
```

其中：

- `Pred_Label = 1` 表示预测存在药物-靶点相互作用。
- `Pred_Label = 0` 表示预测不存在药物-靶点相互作用。

## 6. 注意事项

1. 本系统默认输入是原始 SMILES 和蛋白质序列，会在线提取 SMILES-T5 与 BioT5+ 特征。
2. 如果模型路径或文件名不同，请修改 `config.py`。
3. 如果特征维度不是 768 + 768 = 1536，请确认你的分类器训练时使用的特征维度与网页预测时保持一致。
4. 第一次预测时需要加载大模型，速度会慢一些；后续预测会更快。
