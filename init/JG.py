import argparse
import pandas as pd
import numpy as np
import sys
from typing import List

def extract_zero_runs_from_series(col_values: List[int], min_run_length: int = 1) -> List[int]:
    runs = []
    cnt = 0
    for v in col_values:
        if v == 0:
            cnt += 1
        else:
            if cnt >= min_run_length:
                runs.append(int(cnt))
            cnt = 0
    if cnt >= min_run_length:
        runs.append(int(cnt))
    return runs

def extract_zero_runs(input_csv: str, output_csv: str, min_run_length: int = 1,
                      verbose: bool = True, treat_non_numeric_as_zero: bool = True):
    try:
        df = pd.read_csv(input_csv, header=None, dtype=str)
    except Exception as e:
        print(f"[error] 读取文件失败: {e}", file=sys.stderr)
        raise

    nrows, ncols = df.shape
    if verbose:
        print(f"[info] 载入 {input_csv}: {nrows} 行 × {ncols} 列")

    all_runs = []
    max_runs = 0

    for c in range(ncols):
        col_raw = df.iloc[:, c].values
        col_num = pd.to_numeric(pd.Series(col_raw), errors='coerce')
        if treat_non_numeric_as_zero:
            col_num = col_num.fillna(0)
        else:
            col_num = col_num.fillna(1)
        try:
            col_int = col_num.astype(int).tolist()
        except Exception:
            col_int = [0 if (isinstance(x, (int, float)) and abs(x) < 1e-9) else 1 for x in col_num]
        runs = extract_zero_runs_from_series(col_int, min_run_length=min_run_length)
        all_runs.append(runs)
        max_runs = max(max_runs, len(runs))
        if verbose:
            total_zeros = sum(runs)
            print(f"[col {c}] 找到 {len(runs)} 段 0（总长度 {total_zeros}），段长列表（前 20）: {runs[:20]}")
    out_dict = {}
    for c, runs in enumerate(all_runs):
        padded = runs + [None] * (max_runs - len(runs))
        out_dict[f"col{c}"] = padded

    out_df = pd.DataFrame(out_dict)
    out_df.to_csv(output_csv, index=False, header=True, encoding='utf-8-sig')
    if verbose:
        print(f"[info] 已保存到 {output_csv} (每列为原始列的 0 段长度，空白为无更多段)")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按列统计连续 0 段长度并逐列输出")
    parser.add_argument("--input", required=True, help="输入 CSV 文件路径（默认无 header）")
    parser.add_argument("--output", required=True, help="输出 CSV 文件路径")
    parser.add_argument("--min-run-length", type=int, default=1,
                        help="只保留长度 >= 此值 的 0 段，默认 1")
    parser.add_argument("--silent", dest="silent", action="store_true", help="静默模式，不打印信息")
    parser.add_argument("--treat-non-numeric-as-zero", dest="treat_non_numeric_as_zero",
                        action="store_true", help="把非数值/缺失视为 0（默认开启）")
    parser.set_defaults(treat_non_numeric_as_zero=True)
    args = parser.parse_args()
    extract_zero_runs(args.input, args.output, min_run_length=args.min_run_length,
                      verbose=not args.silent,
                      treat_non_numeric_as_zero=args.treat_non_numeric_as_zero)
