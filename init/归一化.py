import pandas as pd
import numpy as np

def feature_normalization(data: np.ndarray) -> np.ndarray:
    min_vals = np.min(data, axis=0)
    max_vals = np.max(data, axis=0)
    ranges = np.where(max_vals - min_vals == 0, 1, max_vals - min_vals)
    normalized_data = (data - min_vals) / ranges
    return normalized_data

def normalize_vertical_csv(input_path: str, output_path: str):
    df = pd.read_csv(input_path, header=None)
    labels = df.iloc[0, :].tolist()
    features = df.iloc[1:, :].T.to_numpy(dtype=float)
    features_norm = feature_normalization(features)
    df_out = pd.DataFrame(features_norm.T)
    df_out.loc[-1] = labels
    df_out.index = df_out.index + 1
    df_out = df_out.sort_index()

    df_out.to_csv(output_path, index=False, header=False)
    print(f"数据已归一化并保存到: {output_path}")

if __name__ == "__main__":
    input_csv = "E:/我的文档/26字母摩尔斯电码/TE.csv"
    output_csv = "E:/Python/TE.csv"
    normalize_vertical_csv(input_csv, output_csv)
