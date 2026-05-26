import pandas as pd
from imblearn.under_sampling import NeighbourhoodCleaningRule
from collections import Counter

# 定义函数读取 CSV 文件并完成 NCL 下采样
def UnderNCL_CSV(input_file, output_file, label_column, sampling_strategy='auto'):
    """
    从 CSV 文件中读取数据，执行 NCL 下采样，并保存结果。

    参数：
    - input_file: 输入 CSV 文件路径
    - output_file: 输出下采样后的 CSV 文件路径
    - label_column: 标签列名称
    - sampling_strategy: 欠采样策略 ('auto' 或 'all')
    """
    # 读取数据
    df = pd.read_csv(input_file)

    # 提取特征列和标签列
    X = df.drop(label_column, axis=1)  # 特征
    y = df[label_column]  # 标签

    # 显示下采样前每个 label 的数量
    print("下采样前每个 label 的数量:")
    print(y.value_counts())

    # 使用 NeighbourhoodCleaningRule 进行欠采样
    sampler = NeighbourhoodCleaningRule(sampling_strategy=sampling_strategy)
    X_resampled, y_resampled = sampler.fit_resample(X, y)

    # 合并特征和标签
    resampled_data = pd.concat([X_resampled, y_resampled], axis=1)

    # 显示下采样后的每个 label 的数量
    print("\n下采样后每个 label 的数量:")
    print(Counter(y_resampled))

    # 保存下采样后的数据集
    resampled_data.to_csv(output_file, index=False)
    print(f"下采样完成，保存为 '{output_file}'.")

# 示例使用
if __name__ == "__main__":
    # 输入文件路径
    input_csv = 'train_smilesT5_bioT5+.csv'
    output_csv = 'ncl_1_train_smilesT5_bioT5+.csv'

    # 指定标签列名称
    label_col = 'Label'

    # 调用函数进行下采样
    UnderNCL_CSV(input_csv, output_csv, label_col)