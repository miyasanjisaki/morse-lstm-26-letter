import argparse, os, sys
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
EPS = 1e-9

def to_numeric_series(s):
    return pd.to_numeric(s, errors='coerce').dropna().values
def binarize_signal(vals, threshold=None):
    vals = np.asarray(vals)
    if vals.size == 0:
        return np.array([], dtype=int)
    uniq = np.unique(vals)
    if set(uniq).issubset({0,1}):
        return vals.astype(int)
    if threshold is not None:
        return (vals > threshold).astype(int)
    X = vals.reshape(-1, 1)
    try:
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
        centers = km.cluster_centers_.ravel()
        active_label = int(np.argmax(centers))  # 振幅大的那簇视为“有信号”
        return (km.labels_ == active_label).astype(int)
    except Exception:
        thr = np.mean(vals) + 0.2 * np.std(vals)
        return (vals > thr).astype(int)
def merge_short_gaps(seq, max_gap_len=3):
    new_seq = []
    i = 0
    while i < len(seq):
        if seq[i] == 1:
            start = i
            while i < len(seq) and seq[i] == 1:
                i += 1
            new_seq.extend([1] * (i - start))
        else:
            start = i
            while i < len(seq) and seq[i] == 0:
                i += 1
            gap_len = i - start
            if gap_len <= max_gap_len:
                new_seq.append(1)
            else:
                new_seq.extend([0] * gap_len)
    return new_seq
def runs_from_binary(seq):
    if len(seq) == 0:
        return []
    runs = []
    cur = seq[0]
    cnt = 1
    for x in seq[1:]:
        if x == cur:
            cnt += 1
        else:
            runs.append((int(cur), int(cnt)))
            cur = x
            cnt = 1
    runs.append((int(cur), int(cnt)))
    return runs
def fit_2cluster_log(lengths):
    lengths = np.array(lengths, dtype=float)
    if lengths.size < 4:
        return None
    X = np.log(lengths + EPS).reshape(-1, 1)
    try:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(X)
        labels = gmm.predict(X)
        means_log = gmm.means_.ravel()
        means = np.exp(means_log)
        # 把小/大 mean 排序，计算阈值为两均值中点（原尺度）
        idx_sorted = np.argsort(means)
        small_mean = means[idx_sorted[0]]
        large_mean = means[idx_sorted[1]]
        sizes = np.bincount(labels, minlength=2)
        sil = silhouette_score(X, labels) if len(X) > 2 else 0.0
        thresh = (small_mean + large_mean) / 2.0
        return {"thresh": float(thresh), "means": means.tolist(), "sizes": sizes.tolist(), "sil": float(sil), "model": gmm}
    except Exception:
        return None
def choose_threshold_from_lengths(all_lengths, fallback_quantile=0.75):
    info = {}
    if len(all_lengths) == 0:
        return None, {"reason": "no_lengths"}
    res = fit_2cluster_log(all_lengths)
    if res is None:
        # fallback: quantile
        q = np.quantile(np.array(all_lengths), fallback_quantile)
        return float(q), {"reason": "quantile_fallback", "quantile": float(q)}
    res["reason"] = "gmm_ok"
    return float(res["thresh"]), res

def classify_runs_by_threshold(runs, thresh):
    seq = []
    dots = dashes = 0
    for v, l in runs:
        if v == 1:
            if l <= thresh:
                seq.append('.'); dots += 1
            else:
                seq.append('-'); dashes += 1
        else:
            pass
    return seq, {"dots": dots, "dashes": dashes}
def process_file(csv_path, output_csv, method="per-column", factor=1.0, fallback_quantile=0.75, merge_gap=3, verbose=True):
    print("Start!\n")
    df = pd.read_csv(csv_path, header=None)
    ncols = df.shape[1]
    col_vals = []
    for c in range(ncols):
        vals = to_numeric_series(df[c])
        col_vals.append(vals)
    bin_cols = []
    for vals in col_vals:
        bin_cols.append(binarize_signal(vals))
    bin_cols = [merge_short_gaps(seq, max_gap_len=merge_gap) for seq in bin_cols]
    col_runs = []
    col_one_lengths = []
    for seq in bin_cols:
        runs = runs_from_binary(seq)
        col_runs.append(runs)
        ones = [l for v, l in runs if v == 1]
        col_one_lengths.append(ones)
    all_lengths = [l for ones in col_one_lengths for l in ones]
    global_thresh, global_info = choose_threshold_from_lengths(all_lengths, fallback_quantile=fallback_quantile)
    if verbose:
        print("全局 thresh:", global_thresh, "info:", global_info)
    if global_thresh is None:
        if verbose:
            print("没有可用的 '1' 段，无法计算阈值。")
        return
    results = []
    for idx, runs in enumerate(col_runs):
        ones = col_one_lengths[idx]
        used_thresh = None
        info = {}
        if method == "global":
            used_thresh = global_thresh
            info["method"] = "global"
        elif method == "per-column":
            t, info2 = choose_threshold_from_lengths(ones, fallback_quantile=fallback_quantile)
            used_thresh = t if t is not None else global_thresh
            info.update(info2 if isinstance(info2, dict) else {"info": info2})
            info["method"] = "per-column"
        if used_thresh is None:
            seq, stats = [], {"dots": 0, "dashes": 0}
        else:
            seq, stats = classify_runs_by_threshold(runs, used_thresh)
        results.append({
            "column": idx,
            "dot_count": stats["dots"],
            "dash_count": stats["dashes"],
            "sequence": ''.join(seq),
            "threshold_used": used_thresh,
            "info": str(info)
        })
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    if verbose:
        print(f"结果已保存到 {output_csv}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Morse dot/dash extractor from CSV columns")
    parser.add_argument("--csv", required=True, help="输入 CSV 文件路径")
    parser.add_argument("--out", required=True, help="输出解析后的 CSV 文件路径")
    parser.add_argument("--method", choices=["global", "per-column"], default="per-column", help="阈值判定方式")
    parser.add_argument("--factor", type=float, default=1.0, help="阈值缩放因子（当前未使用，保留以兼容旧用法）")
    parser.add_argument("--quantile", type=float, default=0.75, help="GMM 失败时的分位数回退阈值")
    parser.add_argument("--merge_gap", type=int, default=3, help="短间隙合并的最大长度（设为0禁用合并）")
    parser.add_argument("--verbose", action="store_true", help="打印处理过程信息")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    process_file(
        csv_path=args.csv,
        output_csv=args.out,
        method=args.method,
        factor=args.factor,
        fallback_quantile=args.quantile,
        merge_gap=args.merge_gap,
        verbose=args.verbose
    )