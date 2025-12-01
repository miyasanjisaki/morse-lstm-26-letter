import os
import argparse
import pandas as pd
import numpy as np
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.cluster import KMeans

MORSE_TABLE = {
    "A": ".-",   "B": "-...", "C": "-.-.", "D": "-..",  "E": ".",
    "F": "..-.", "G": "--.",  "H": "....", "I": "..",   "J": ".---",
    "K": "-.-",  "L": ".-..", "M": "--",   "N": "-.",   "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.",  "S": "...",  "T": "-",
    "U": "..-",  "V": "...-", "W": ".--",  "X": "-..-", "Y": "-.--",
    "Z": "--.."
}
CODE_TO_LETTER = {v: k for k, v in MORSE_TABLE.items()}

def runs_from_binary(arr):
    runs = []
    n = len(arr)
    i = 0
    while i < n:
        if arr[i] == 1:
            s = i
            while i < n and arr[i] == 1:
                i += 1
            runs.append((s, i))
        else:
            i += 1
    return runs
class SeqRunDataset(Dataset):
    def __init__(self, train_csv):
        df = pd.read_csv(train_csv, dtype=str, header=0)
        self.samples = []
        ncols = df.shape[1]
        col_is_label = [False] * ncols
        for c in range(ncols):
            vals = df.iloc[:, c].dropna().astype(str).str.strip().values
            if len(vals) == 0:
                continue
            uniq = set(vals[:min(200, len(vals))])
            if any(v in {'.', '-'} for v in uniq):
                col_is_label[c] = True

        used = [False] * ncols
        for c in range(ncols):
            if col_is_label[c]:
                signal_col = None
                if c - 1 >= 0:
                    try:
                        pd.to_numeric(df.iloc[:, c-1], errors='coerce')
                        signal_col = c - 1
                    except Exception:
                        signal_col = None
                if signal_col is None and c + 1 < ncols:
                    try:
                        pd.to_numeric(df.iloc[:, c+1], errors='coerce')
                        signal_col = c + 1
                    except Exception:
                        signal_col = None
                if signal_col is None:
                    continue
                if used[signal_col] or used[c]:
                    continue
                used[signal_col] = used[c] = True

                # 读取信号和标签列
                sig_raw = df.iloc[:, signal_col].fillna('0').astype(str).values
                lbl_raw = df.iloc[:, c].fillna('').astype(str).values
                sig_num = pd.to_numeric(pd.Series(sig_raw), errors='coerce').fillna(0).astype(int).values

                runs = runs_from_binary(sig_num)
                for (s, e) in runs:
                    seq = sig_num[s:e].astype(np.float32)
                    lbls = []
                    for k in range(s, e):
                        v = lbl_raw[k].strip() if isinstance(lbl_raw[k], str) else ''
                        if v == '.':
                            lbls.append(0)
                        elif v == '-':
                            lbls.append(1)
                        else:
                            lbls.append(0 if signal_col != 1 else 1)
                    if len(lbls) == 0:
                        continue
                    seq_tensor = torch.from_numpy(seq).view(-1, 1)
                    lbl_tensor = torch.tensor(lbls, dtype=torch.long)
                    self.samples.append((seq_tensor, lbl_tensor))
        if len(self.samples) == 0 and ncols >= 2:
            try:
                sigs = pd.to_numeric(df.iloc[:, 0], errors='coerce').fillna(0).astype(int).values
                lbls_col = df.iloc[:, 1].astype(str).fillna('').values
                runs = runs_from_binary(sigs)
                for (s, e) in runs:
                    seq = sigs[s:e].astype(np.float32)
                    lbls = [0 if lbls_col[k].strip() == '.' else 1 for k in range(s, e)]
                    if len(lbls) == 0:
                        continue
                    self.samples.append((torch.from_numpy(seq).view(-1,1), torch.tensor(lbls, dtype=torch.long)))
            except Exception:
                pass
        if len(self.samples) == 0:
            raise ValueError("训练集未能生成样本：请确保训练 CSV 含有信号列和对应的 '.'/'-' 标签列（或列对）")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]
def collate_batch(batch):
    seqs, lbls = zip(*batch)
    lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
    padded_seqs = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    padded_lbls = pad_sequence(lbls, batch_first=True, padding_value=-1)
    return padded_seqs, lengths, padded_lbls
class SeqLabelLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional, dropout=0.1)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 2)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        logits = self.fc(out)
        return logits
def train(model, dataloader, device, epochs=10, lr=1e-3, save_path=None, log_path="train_log.csv"):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    history = []

    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, lengths, y in dataloader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x, lengths)

            # loss
            loss = criterion(logits.view(-1,2), y.view(-1))
            loss.backward()
            opt.step()
            total_loss += loss.item()

            # acc
            preds = logits.argmax(dim=-1)  # shape (batch, seq_len)
            mask = (y != -1)
            correct += ((preds == y) & mask).sum().item()
            total += mask.sum().item()

        acc = correct / total if total > 0 else 0
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {ep}/{epochs} loss={avg_loss:.6f} acc={acc:.4f}")

        history.append((ep, avg_loss, acc))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Saved model to {save_path}")
    if log_path:
        log_df = pd.DataFrame(history, columns=["epoch", "loss", "acc"])
        log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
        print(f"Saved training log to {log_path}")


def predict_columns(model, test_csv, output_csv, device, verbose=True):
    df = pd.read_csv(test_csv, header=None, dtype=str)
    nrows, ncols = df.shape
    if verbose:
        print(f"[predict] test_csv rows={nrows} cols={ncols}")
    out_df = pd.DataFrame({c: [''] * nrows for c in range(ncols)})
    model.to(device)
    model.eval()
    for c in range(ncols):
        col_series = pd.to_numeric(df.iloc[:, c], errors='coerce').fillna(0).astype(int).values
        if verbose:
            nonzero = int((col_series == 1).sum())
            print(f"[predict] col {c}: nonzero_count={nonzero}")
        runs = runs_from_binary(col_series)
        if verbose:
            print(f"[predict] col {c}: runs_found={len(runs)}")
        for (s, e) in runs:
            if s >= e:
                continue
            seq_np = col_series[s:e].astype(np.float32)
            seq_tensor = torch.from_numpy(seq_np).view(1, -1, 1).to(device)
            lengths = torch.tensor([seq_tensor.size(1)], dtype=torch.long).to(device)
            with torch.no_grad():
                logits = model(seq_tensor, lengths)
            if logits.dim() == 3:
                preds = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
            elif logits.dim() == 2:
                p = logits.argmax(dim=1).item()
                preds = np.array([p] * (e - s), dtype=int)
            else:
                raise RuntimeError("Unexpected logits dim: " + str(logits.dim()))
            for i_offset, p in enumerate(preds):
                out_df.at[s + i_offset, c] = '.' if int(p) == 0 else '-'

    out_df = out_df.fillna('').astype(str)
    if verbose:
        non_empty_cells = (out_df.values != '').sum()
        print(f"[predict] total non-empty predictions: {non_empty_cells} / {out_df.size}")
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(output_csv, index=False, header=False, encoding='utf-8-sig')
    if verbose:
        print(f"[predict] saved predictions to {output_csv}")

def detect_space_threshold_per_column_v2(space_lengths, verbose=False):
    import numpy as np
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    if space_lengths is None or len(space_lengths) == 0:
        if verbose:
            print("    [detect] empty space_lengths -> default 2")
        return 2, None

    arr = np.array(space_lengths, dtype=float)
    arr = arr[arr > 0]  # 忽略 0 长度（若存在）
    if arr.size < 3:
        if verbose:
            print(f"    [detect] too few samples ({arr.size}) -> default 2")
        return 2, None

    logx = np.log1p(arr).reshape(-1, 1)
    scaler = StandardScaler()
    try:
        x_scaled = scaler.fit_transform(logx)
    except Exception:
        x_scaled = logx

    best_model = None
    best_bic = np.inf
    best_n = None
    for n_comp in (2, 3):
        try:
            gm = GaussianMixture(n_components=n_comp, covariance_type='full',
                                 random_state=42, n_init=8, max_iter=500)
            gm.fit(x_scaled)
            bic = gm.bic(x_scaled)
            if verbose:
                try:
                    sil = silhouette_score(x_scaled, gm.predict(x_scaled))
                    print(f"    [detect] GMM n={n_comp} bic={bic:.2f} sil={sil:.3f}")
                except Exception:
                    print(f"    [detect] GMM n={n_comp} bic={bic:.2f}")
            if bic < best_bic:
                best_bic = bic
                best_model = gm
                best_n = n_comp
        except Exception as e:
            if verbose:
                print(f"    [detect] GMM n={n_comp} failed: {e}")
            continue
    if best_model is None:
        med = np.median(arr)
        iqr = np.subtract(*np.percentile(arr, [75, 25]))
        fallback = int(max(2, med + 1.5 * iqr))
        if verbose:
            print(f"    [detect] all clustering failed -> fallback threshold={fallback}")
        return fallback, None

    means_scaled = best_model.means_.reshape(-1, 1)
    try:
        means_log = scaler.inverse_transform(means_scaled).flatten()
    except Exception:
        means_log = means_scaled.flatten()
    centers = np.expm1(means_log)
    sort_idx = np.argsort(centers)
    centers_sorted = centers[sort_idx]
    labels = best_model.predict(x_scaled)
    counts = np.bincount(labels)
    counts_sorted = counts[sort_idx]
    if verbose:
        print(f"    [detect] centers={centers_sorted.tolist()}, counts={counts_sorted.tolist()}")

    min_count = max(2, int(0.03 * arr.size))  # 至少 3% 或 2 个样本
    if (counts_sorted < min_count).any():
        med = np.median(arr)
        iqr = np.subtract(*np.percentile(arr, [75, 25]))
        fallback = max(2, med + 1.5 * iqr)
        if verbose:
            print(f"    [detect] small cluster detected -> fallback threshold={fallback}")
        return int(fallback), None

    if best_n == 3:
        t1 = float((centers_sorted[0] + centers_sorted[1]) / 2.0)
        t2 = float((centers_sorted[1] + centers_sorted[2]) / 2.0)
        if verbose:
            print(f"    [detect] 3 clusters -> t1={t1:.2f}, t2={t2:.2f}")
        return t1, t2
    else:

        t = float((centers_sorted[0] + centers_sorted[1]) / 2.0)
        if verbose:
            print(f"    [detect] 2 clusters -> t={t:.2f}")
        return t, None

def translate_morse_to_letters(input_csv, output_csv, verbose=True):
    import re
    df = pd.read_csv(input_csv, header=None, dtype=str)
    if df.empty:
        if verbose:
            print(f"[translate] input CSV is empty")
        return

    morse_codes = df.iloc[0].fillna("").astype(str).tolist()
    translated_cols = []

    for col_idx, morse_str in enumerate(morse_codes):
        if verbose:
            print(f"[translate] col {col_idx}: raw='{morse_str}'")

        if morse_str is None:
            morse_str = ""
        s = str(morse_str)
        s = re.sub(r'[\t\r\n\f\v]+', ' ', s)
        s = s.strip()

        if s == "":
            translated_cols.append("")
            if verbose:
                print(f"[translate] col {col_idx}: empty -> ''")
            continue

        word_parts = re.split(r' {2,}', s)

        translated_words = []
        for wp in word_parts:
            tokens = [tok for tok in wp.split(' ') if tok != '']
            letters = []
            for tok in tokens:
                code = re.sub(r'[^.-]', '', tok)
                if code == "":
                    letters.append('?')
                    if verbose:
                        print(f"  [translate] col {col_idx}: token '{tok}' -> cleaned '' -> '?'")
                    continue
                letter = CODE_TO_LETTER.get(code)
                if letter is None:
                    letters.append('?')
                    if verbose:
                        print(f"  [translate] col {col_idx}: code '{code}' not in table -> '?'")
                else:
                    letters.append(letter)
            translated_words.append(''.join(letters))

        translated_text = ' '.join(translated_words)
        translated_cols.append(translated_text)
        if verbose:
            print(f"[translate] col {col_idx}: result='{translated_text}'")

    out_df = pd.DataFrame([translated_cols])
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out_df.to_csv(output_csv, index=False, header=False, encoding='utf-8-sig')
    if verbose:
        print(f"[translate] saved translated letters to {output_csv}")

def compress_morse_v2(input_csv, output_csv, auto_space=False, verbose=True,
                      word_multiplier=3.0,
                      manual_letter_threshold=80,
                      manual_word_threshold=1000,
                      thresholds_csv=None):

    df = pd.read_csv(input_csv, header=None, dtype=str)
    nrows, ncols = df.shape
    if verbose:
        print(f"[compress_v2] input CSV rows={nrows}, cols={ncols}")

    thresholds_map = {}  # col_idx -> (letter_thr (int|None), word_thr (int|None))
    if thresholds_csv:
        try:
            thr_df = pd.read_csv(thresholds_csv, dtype=str)
            cols_low = [c.lower() for c in thr_df.columns]
            if {'col', 'letter_threshold'}.issubset(set(cols_low)):
                col_name = thr_df.columns[cols_low.index('col')]
                lt_name = thr_df.columns[cols_low.index('letter_threshold')]
                wt_name = None
                if 'word_threshold' in cols_low:
                    wt_name = thr_df.columns[cols_low.index('word_threshold')]
                for _, row in thr_df.iterrows():
                    try:
                        col_idx = int(row[col_name])
                    except Exception:
                        continue
                    lt = None
                    wt = None
                    vlt = row.get(lt_name, "")
                    if pd.notna(vlt) and str(vlt).strip() != "":
                        try:
                            lt = int(float(vlt))
                        except Exception:
                            lt = None
                    if wt_name:
                        vwt = row.get(wt_name, "")
                        if pd.notna(vwt) and str(vwt).strip() != "":
                            try:
                                wt = int(float(vwt))
                            except Exception:
                                wt = None
                    thresholds_map[col_idx] = (lt, wt)
            else:
                thr_df = pd.read_csv(thresholds_csv, header=None, dtype=str)
                for _, row in thr_df.iterrows():
                    try:
                        col_idx = int(row[0])
                    except Exception:
                        continue
                    lt = None
                    wt = None
                    if len(row) > 1 and pd.notna(row[1]) and str(row[1]).strip() != "":
                        try:
                            lt = int(float(row[1]))
                        except Exception:
                            lt = None
                    if len(row) > 2 and pd.notna(row[2]) and str(row[2]).strip() != "":
                        try:
                            wt = int(float(row[2]))
                        except Exception:
                            wt = None
                    thresholds_map[col_idx] = (lt, wt)
            if verbose:
                print(f"[compress_v2] loaded thresholds for cols: {sorted(thresholds_map.keys())}")
        except Exception as e:
            if verbose:
                print(f"[compress_v2] failed to read thresholds_csv '{thresholds_csv}': {e}")
            thresholds_map = {}

    col_data_list = []
    col_space_lengths = []
    for c in range(ncols):
        col_data = df.iloc[:, c].fillna("").astype(str).tolist()
        col_data_list.append(col_data)
        space_lengths = []
        space_count = 0
        for val in col_data:
            if val.strip() == "":
                space_count += 1
            else:
                if space_count > 0:
                    space_lengths.append(space_count)
                    space_count = 0
        if space_count > 0:
            space_lengths.append(space_count)
        col_space_lengths.append(space_lengths)

    processed_cols = []

    for c, col_data in enumerate(col_data_list):
        t1 = None
        t2 = None
        if c in thresholds_map:
            t1, t2 = thresholds_map[c]
            if verbose:
                print(f"[compress_v2] col {c}: using thresholds from file -> t1={t1}, t2={t2}")
        elif manual_letter_threshold is not None:
            t1 = manual_letter_threshold
            t2 = manual_word_threshold
            if verbose:
                print(f"[compress_v2] col {c}: using manual global thresholds -> t1={t1}, t2={t2}")
        elif auto_space and col_space_lengths[c]:
            if verbose:
                print(f"[compress_v2] col {c}: analyzing {len(col_space_lengths[c])} space segments (auto detect)")
            t1, t2 = detect_space_threshold_per_column_v2(col_space_lengths[c], verbose=verbose)
            if verbose:
                print(f"[compress_v2] col {c}: detected t1={t1}, t2={t2}")
        else:
            t1, t2 = 2, None
            if verbose:
                print(f"[compress_v2] col {c}: default thresholds t1={t1}, t2={t2}")

        compressed = []
        i = 0
        while i < len(col_data):
            val = col_data[i].strip()
            if val == "":  # 空格段
                space_count = 0
                while i < len(col_data) and col_data[i].strip() == "":
                    space_count += 1
                    i += 1

                if t2 is not None:
                    if space_count < (t1 if t1 is not None else 2):
                        continue
                    elif space_count < t2:
                        compressed.append(" ")
                    else:
                        compressed.append("  ")
                else:
                    base_t = t1 if t1 is not None else 2
                    if space_count < base_t:
                        continue
                    elif space_count >= base_t * word_multiplier:
                        compressed.append("  ")
                    else:
                        compressed.append(" ")
            elif val in ('.', '-'):
                current_symbol = val
                compressed.append(current_symbol)
                i += 1
                while i < len(col_data) and col_data[i].strip() == current_symbol:
                    i += 1
            else:
                i += 1

        col_str = ''.join(compressed)
        col_str = re.sub(r' {3,}', '  ', col_str)  # 规整
        processed_cols.append(col_str)
        if verbose:
            print(f"[compress_v2] col {c}: {col_str}")

    out_df = pd.DataFrame([processed_cols])
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out_df.to_csv(output_csv, index=False, header=False, encoding='utf-8-sig')
    if verbose:
        print(f"[compress_v2] saved compressed CSV to {output_csv}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--save-path", default="morse_seq_lstm.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--manual-letter-threshold", type=int, default=None,
                        help="全局手动设定字母间隔阈值（int），若设置会优先使用，覆盖自动检测")
    parser.add_argument("--manual-word-threshold", type=int, default=None,
                        help="全局手动设定单词间隔阈值（int，可选）。若未设置，使用 word-multiplier 策略")
    parser.add_argument("--thresholds-csv", type=str, default=None,
                        help="可选：逐列阈值 CSV 文件路径，格式：col,letter_threshold,word_threshold。col 为 0 基列索引；word_threshold 可为空。")
    parser.add_argument("--word-multiplier", type=float, default=3.0,
                        help="当只有 letter-threshold 时，space_len >= letter_threshold * word_multiplier 判为单词间隔（默认 3.0）。")
    parser.add_argument("--no-auto-space", action="store_true", help="禁用自动空格检测，使用默认阈值")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("步骤 1: 训练 LSTM 模型并预测摩尔斯码")
    print("=" * 60)
    print("Loading training data...")
    dataset = SeqRunDataset(args.train_csv)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)

    print("Building model...")
    model = SeqLabelLSTM(input_size=1, hidden_size=args.hidden_size,
                         num_layers=args.num_layers, bidirectional=args.bidirectional)

    print("Training...")
    train(model, loader, device, epochs=args.epochs, lr=args.lr, save_path=args.save_path)

    print("Predicting test columns...")
    output_csv_1 = "ansn.csv"
    predict_columns(model, args.test_csv, output_csv_1, device)

    print("\n" + "=" * 60)
    print("步骤 2: 压缩摩尔斯码预测结果")
    print("=" * 60)
    output_csv_2 = "daan2.csv"
    compress_morse_v2(output_csv_1, output_csv_2, auto_space=not args.no_auto_space)

    print("\n" + "=" * 60)
    print("步骤 3: 翻译摩尔斯码为字母")
    print("=" * 60)
    output_csv_3 = "letters.csv"
    translate_morse_to_letters(output_csv_2, output_csv_3)

    print("\n" + "=" * 60)
    print("完成！生成的文件：")
    print(f"  1. {output_csv_1} - 原始预测结果（点划）")
    print(f"  2. {output_csv_2} - 压缩后的摩尔斯码")
    print(f"  3. {output_csv_3} - 翻译后的字母")
    print("=" * 60)

if __name__ == "__main__":
    main()
