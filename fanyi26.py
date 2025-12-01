#!/usr/bin/env python3
import pandas as pd
import os
import numpy as np
from sklearn.cluster import KMeans

def compress_morse(input_csv, output_csv, auto_space=True, verbose=True):
    """
    按列压缩 Morse 预测结果：
      1. 逐列读取整列数据
      2. 按段处理（符号段/空格段）
      3. 连续符号段压缩成一个
      4. 空格段根据 K-Means 自动检测长度：短空格删除，长空格保留一个
      5. 输出 CSV，每列压缩成一行
    """
    df = pd.read_csv(input_csv, header=None, dtype=str)
    nrows, ncols = df.shape
    if verbose:
        print(f"[compress] input CSV rows={nrows}, cols={ncols}")

    col_data_list = []
    all_space_lengths = []
    for c in range(ncols):
        col_data = df.iloc[:, c].fillna("").astype(str).tolist()
        col_data_list.append(col_data)

        space_count = 0
        for val in col_data:
            if val.strip() == "":
                space_count += 1
            else:
                if space_count > 0:
                    all_space_lengths.append(space_count)
                    space_count = 0
        if space_count > 0:
            all_space_lengths.append(space_count)
    if auto_space and all_space_lengths:
        lengths_arr = np.array(all_space_lengths).reshape(-1,1)
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(lengths_arr)
        centers = kmeans.cluster_centers_.flatten()
        threshold = min(centers)
        if verbose:
            print(f"[compress] K-Means space threshold determined: {threshold:.2f}")
    else:
        threshold = 2
        if verbose:
            print(f"[compress] Using default space threshold: {threshold}")

    processed_cols = []
    for c, col_data in enumerate(col_data_list):
        compressed = []
        i = 0
        while i < len(col_data):
            val = col_data[i].strip()
            if val == "":  # 空格段
                space_count = 0
                while i < len(col_data) and col_data[i].strip() == "":
                    space_count += 1
                    i += 1
                if space_count >= threshold:
                    compressed.append(" ")  # 长空格保留一个
            elif val in ('.', '-'):  # 符号段
                current_symbol = val
                compressed.append(current_symbol)  # 压缩连续重复符号为一个
                i += 1
                while i < len(col_data) and col_data[i].strip() == current_symbol:
                    i += 1  # 跳过连续相同符号
            else:
                i += 1  # 其他字符直接跳过

        col_str = ''.join(compressed)
        processed_cols.append(col_str)

        if verbose:
            print(f"[compress] col {c}: {col_str}")

    # 输出 CSV，每列压缩成一行
    out_df = pd.DataFrame([processed_cols])
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out_df.to_csv(output_csv, index=False, header=False, encoding='utf-8-sig')
    if verbose:
        print(f"[compress] saved compressed CSV to {output_csv}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Compress Morse CSV, keep one symbol per consecutive run, auto handle spaces using K-Means"
    )
    parser.add_argument("--input-csv", required=True, help="输入预测点杠 CSV 文件路径")
    parser.add_argument("--output-csv", required=True, help="输出压缩后的 CSV 文件路径")
    parser.add_argument("--no-auto-space", action="store_true", help="禁用自动空格检测，使用默认阈值")
    args = parser.parse_args()

    compress_morse(
        args.input_csv,
        args.output_csv,
        auto_space=not args.no_auto_space
    )
