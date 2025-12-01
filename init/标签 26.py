#!/usr/bin/env python3
import pandas as pd
import numpy as np

def runs_from_binary(seq):
    runs = []
    if len(seq) == 0:
        return runs
    cur = seq[0]
    start_idx = 0
    cnt = 1
    for i, x in enumerate(seq[1:], start=1):
        if x == cur:
            cnt += 1
        else:
            if cur == 1:
            cur = x
            start_idx = i
            cnt = 1
    if cur == 1:
        runs.append((start_idx, len(seq)-1, cnt))
    return runs

def process_csv(csv_path, out_file):
    df = pd.read_csv(csv_path, header=None)
    all_segments = []
    for col_idx in range(df.shape[1]):
        seq = df[col_idx].dropna().astype(int).tolist()
        runs = runs_from_binary(seq)
        segs = pd.DataFrame(runs, columns=[f"{col_idx+1}_start", f"{col_idx+1}_end", f"{col_idx+1}_length"])
        all_segments.append(segs)
    max_len = max(len(s) for s in all_segments)
    for i in range(len(all_segments)):
        s = all_segments[i]
        if len(s) < max_len:
            n_nan = max_len - len(s)
            nan_df = pd.DataFrame({c: [np.nan]*n_nan for c in s.columns})
            all_segments[i] = pd.concat([s, nan_df], ignore_index=True)
    out_df = pd.concat(all_segments, axis=1)
    out_df.to_csv(out_file, index=False)
    print(f"所有列处理完成，保存到 {out_file}")

if __name__ == "__main__":
    process_csv("E:/Python/26zm.csv", "E:/Python/letters_26.csv")
