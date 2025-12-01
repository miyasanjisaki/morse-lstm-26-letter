import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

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
            raise ValueError("训练集未能生成样本：请确保训练 CSV 含有信号列和对应的 '.'/'-' 标签列”)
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
def train(model, dataloader, device, epochs=10, lr=1e-3, save_path=None):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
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
        print(f"Epoch {ep}/{epochs} loss={total_loss/len(dataloader):.6f} acc={acc:.4f}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Saved model to {save_path}")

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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--save-path", default="morse_seq_lstm.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading training data...")
    dataset = SeqRunDataset(args.train_csv)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)

    print("Building model...")
    model = SeqLabelLSTM(input_size=1, hidden_size=args.hidden_size,
                         num_layers=args.num_layers, bidirectional=args.bidirectional)

    print("Training...")
    train(model, loader, device, epochs=args.epochs, lr=args.lr, save_path=args.save_path)

    print("Predicting test columns...")
    predict_columns(model, args.test_csv, args.output_csv, device)

if __name__ == "__main__":
    main()
