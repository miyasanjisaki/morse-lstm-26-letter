import argparse
import pandas as pd
import numpy as np


def to_numeric_series(s):
    return pd.to_numeric(s, errors='coerce').dropna().values
def runs_from_binary(seq):
    runs = []
    if len(seq) == 0:
        return runs
    cur = seq[0]
    start = 0
    for i in range(1, len(seq)):
        if seq[i] != cur:
            runs.append((cur, start, i - 1, i - start))
            cur = seq[i]
            start = i
    runs.append((cur, start, len(seq) - 1, len(seq) - start))
    return runs

def remove_short_ones(seq, min_len):
    seq = list(seq)
    runs = runs_from_binary(seq)
    for v, start, end, length in runs:
        if v == 1 and length < min_len:
            for i in range(start, end + 1):
                seq[i] = 0
    return seq

def process_file(input_csv, output_csv, min_len):
    df = pd.read_csv(input_csv, header=None)
    ncols = df.shape[1]
    cleaned_cols = []

    for c in range(ncols):
        vals = to_numeric_series(df[c])
        cleaned = remove_short_ones(vals, min_len)
        cleaned_cols.append(cleaned)
    max_len = max(len(col) for col in cleaned_cols)
    cleaned_data = np.zeros((max_len, ncols))
    for i, col in enumerate(cleaned_cols):
        cleaned_data[:len(col), i] = col
    cleaned_df = pd.DataFrame(cleaned_data.astype(int))
    cleaned_df.to_csv(output_csv, index=False, header=False, encoding="utf-8-sig")
    print(f"清理后的数据已保存到 {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean short 1s in Morse dash sequences")
    parser.add_argument("--csv", required=True, help="输入 CSV 文件路径")
    parser.add_argument("--out", required=True, help="输出清理后的 CSV 文件路径")
    parser.add_argument("--min_len", type=int, required=True, help="保留杠的最短长度，短于此长度的 1 将被删除")
    process_file(args.csv, args.out, args.min_len)
