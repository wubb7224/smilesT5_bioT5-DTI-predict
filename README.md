# DTI Prediction Based on SMILES-T5, BioT5+ and LightGBM-XGBoost Ensemble

本项目用于药物-靶点相互作用（Drug-Target Interaction, DTI）预测。项目整体流程包括药物 SMILES 特征提取、蛋白质序列特征提取、药物-靶点样本特征拼接、NCL 样本处理、LightGBM 与 XGBoost 集成模型训练，以及独立测试集预测与泛化性能评估。

项目主要使用 **SMILES-T5** 提取药物分子特征，使用 **BioT5+** 提取蛋白质序列特征，并结合 **NCL** 方法处理数据中的类别不平衡问题。最终采用 **LightGBM 与 XGBoost 加权融合模型** 进行 DTI 分类预测。

---

## 1. 项目结构

```text
project/
│
├── bioT5+/                         
│   └── BioT5+ 模型或相关文件
│
├── smilesT5/                       
│   └── SMILES-T5 模型或相关文件
│
├── database/                       
│   └── 项目数据集、特征文件、训练数据、测试数据等
│
├── DTI_Web_Predictor/              
│   └── Web 端预测系统
│
├── 1 drug feature extraction smilesT5.py
│   └── 使用 SMILES-T5 提取药物 SMILES 特征
│
├── 2 protein feature extraction bioT5+.py
│   └── 使用 BioT5+ 提取蛋白质序列特征
│
├── 3 NCL.py
│   └── 使用 NCL 方法进行样本处理
│
├── 4 lightgbm&xgboost 10_fold.py
│   └── LightGBM + XGBoost 十折交叉验证训练
│
└── 5 lightgbm&xgboost test.py
    └── 使用独立测试集进行预测，并输出评价指标
```

---

## 2. 项目流程

本项目的整体运行流程如下：

```text
药物 SMILES 数据
        │
        ▼
SMILES-T5 提取药物特征
        │
        ▼
蛋白质序列数据
        │
        ▼
BioT5+ 提取蛋白质特征
        │
        ▼
用户自行拼接药物-靶点样本特征
        │
        ▼
NCL 样本处理
        │
        ▼
LightGBM + XGBoost 十折交叉验证训练
        │
        ▼
独立测试集预测
        │
        ▼
输出评价指标并评估模型泛化性能
```

---

## 3. 环境要求

建议使用 Python 3.8 及以上版本。

主要依赖库包括：

```bash
pip install numpy
pip install pandas
pip install scikit-learn
pip install lightgbm
pip install xgboost
pip install torch
pip install transformers
pip install tqdm
pip install joblib
```

如果需要运行 Web 预测系统，还需要根据 `DTI_Web_Predictor` 文件夹中的实际代码安装对应依赖，例如：

```bash
pip install flask
```

或：

```bash
pip install streamlit
```

具体依赖请以 Web 端预测系统中的实际代码为准。

---

## 4. 数据说明

本项目所需数据已经直接提供在 `database/` 文件夹中，用户无需自行准备或重新构建原始数据格式。

`database/` 文件夹中通常包含：

- 药物 SMILES 数据
- 蛋白质序列数据
- 训练集数据
- 独立测试集数据
- 标签文件
- 药物特征文件
- 蛋白质特征文件
- 拼接后的药物-靶点样本特征

需要注意的是，药物特征和蛋白质特征分别提取完成后，需要用户根据项目提供的药物-靶点对应关系，自行完成药物-靶点样本特征拼接。

---

## 5. 使用方法

### 5.1 提取药物特征

运行以下脚本，使用 SMILES-T5 对药物 SMILES 表达式进行特征提取：

```bash
python "1 drug feature extraction smilesT5.py"
```

运行后将生成药物分子特征文件。

---

### 5.2 提取蛋白质特征

运行以下脚本，使用 BioT5+ 对蛋白质氨基酸序列进行特征提取：

```bash
python "2 protein feature extraction bioT5+.py"
```

运行后将生成蛋白质序列特征文件。

---

### 5.3 拼接药物-靶点样本特征

药物特征和蛋白质特征提取完成后，需要用户根据项目提供的药物-靶点对应关系，自行完成样本拼接。

拼接后的样本特征一般由两部分组成：

```text
DTI_Feature = [Drug_Feature, Protein_Feature]
```

其中：

- `Drug_Feature` 表示由 SMILES-T5 提取的药物特征；
- `Protein_Feature` 表示由 BioT5+ 提取的蛋白质特征；
- `DTI_Feature` 表示最终输入模型的药物-靶点联合特征。

拼接完成后的样本特征将作为后续 NCL 样本处理、模型训练和测试的输入。

---

### 5.4 NCL 样本处理

为了缓解 DTI 数据中正负样本不平衡的问题，本项目使用 NCL 方法对训练样本进行处理：

```bash
python "3 NCL.py"
```

该步骤主要用于减少多数类样本和噪声样本对模型训练的影响，从而提升模型的分类性能和稳定性。

---

### 5.5 十折交叉验证训练模型

运行以下脚本进行 LightGBM 与 XGBoost 加权融合模型训练：

```bash
python "4 lightgbm&xgboost 10_fold.py"
```

该脚本会进行十折交叉验证，并输出模型在不同折上的评价指标。

十折交叉验证使用的评价指标包括：

| 指标 | 含义 |
|---|---|
| SN | 敏感性，Sensitivity |
| SP | 特异性，Specificity |
| MCC | Matthews 相关系数 |
| ACC | 准确率，Accuracy |
| AUPR | PR 曲线下面积 |
| AUC | ROC 曲线下面积 |

十折交叉验证结果主要用于评估模型在训练数据划分下的整体性能和稳定性。

---

### 5.6 独立测试集预测

训练完成后，可以使用以下脚本在独立测试集上进行预测：

```bash
python "5 lightgbm&xgboost test.py"
```

该脚本不仅会输出测试集预测结果，还会计算独立测试集上的评价指标，用于评估模型在未参与训练数据上的泛化性能。

测试阶段输出的评价指标同样包括：

| 指标 | 含义 |
|---|---|
| SN | 敏感性，Sensitivity |
| SP | 特异性，Specificity |
| MCC | Matthews 相关系数 |
| ACC | 准确率，Accuracy |
| AUPR | PR 曲线下面积 |
| AUC | ROC 曲线下面积 |

独立测试集结果可以用于判断模型是否具有较好的泛化能力。

---

## 6. Web 预测系统

`DTI_Web_Predictor/` 文件夹中存放 Web 端预测系统代码。

进入该文件夹：

```bash
cd DTI_Web_Predictor
```

根据项目实际入口文件运行，例如：

```bash
python app.py
```

或：

```bash
streamlit run app.py
```

Web 系统一般支持输入药物 SMILES 和蛋白质序列，并输出药物-靶点相互作用预测结果或预测概率。

---

## 7. 模型方法说明

### 7.1 药物特征提取

本项目使用 SMILES-T5 对药物分子的 SMILES 表达式进行编码。SMILES-T5 能够从分子序列中学习药物结构信息，并生成对应的药物特征向量。

### 7.2 蛋白质特征提取

本项目使用 BioT5+ 对蛋白质氨基酸序列进行编码。BioT5+ 能够从蛋白质序列中提取生物语义特征，并生成对应的蛋白质特征向量。

### 7.3 药物-靶点特征拼接

药物特征和蛋白质特征分别提取完成后，需要根据药物-靶点样本对应关系，将二者进行拼接，形成最终输入模型的联合特征。

```text
DTI_Feature = [Drug_Feature, Protein_Feature]
```

该联合特征用于表示一个具体的药物-靶点样本。

### 7.4 NCL 数据处理

由于 DTI 数据集中通常存在正负样本不平衡的问题，本项目使用 NCL 方法对训练样本进行处理，以降低类别不平衡和噪声样本对模型训练的影响。

### 7.5 LightGBM 与 XGBoost 加权融合

本项目采用 LightGBM 与 XGBoost 两个机器学习模型进行集成预测。两个模型分别输出样本属于正类的预测概率，然后通过加权融合得到最终预测结果：

```text
P_final = w1 * P_XGBoost + w2 * P_LightGBM
```

其中，`w1` 和 `w2` 表示模型融合权重。

LightGBM 和 XGBoost 在特征处理、树模型构建和泛化能力方面具有一定互补性，因此采用加权融合方式可以提升模型预测的稳定性和综合表现。

---

## 8. 评价指标说明

本项目主要使用以下指标评价模型性能：

| 指标 | 英文名称 | 说明 |
|---|---|---|
| SN | Sensitivity | 敏感性，用于衡量模型识别正样本的能力 |
| SP | Specificity | 特异性，用于衡量模型识别负样本的能力 |
| MCC | Matthews Correlation Coefficient | Matthews 相关系数，用于综合评价二分类模型性能 |
| ACC | Accuracy | 准确率，用于衡量整体预测正确比例 |
| AUPR | Area Under Precision-Recall Curve | PR 曲线下面积，适合评价类别不平衡情况下的模型表现 |
| AUC | Area Under ROC Curve | ROC 曲线下面积，用于衡量模型整体分类能力 |

十折交叉验证结果主要反映模型在训练数据上的稳定性，独立测试集结果则用于进一步评价模型的泛化性能。

---

