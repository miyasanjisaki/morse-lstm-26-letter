import argparse
import os
import pandas as pd
import torch
import torch.nn as nn
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

# ------------------ Dataset ------------------
class MorseDatasetColumn(Dataset):
    def __init__(self, csv_path, normalize=True, remove_outliers=True, augment=False):
        self.data = pd.read_csv(csv_path, header=None)
        self.samples = []
        self.augment = augment

        for col in self.data.columns:
            label = str(self.data[col].iloc[0]).strip()
            seq_values = self.data[col].iloc[1:].dropna().values.astype(float)

            # 异常值剔除
            if remove_outliers and len(seq_values) > 0:
                mean, std = np.mean(seq_values), np.std(seq_values)
                seq_values = seq_values[np.abs(seq_values - mean) < 3*std]

            # 特征归一化
            if normalize and len(seq_values) > 0:
                min_val, max_val = np.min(seq_values), np.max(seq_values)
                if max_val > min_val:
                    seq_values = (seq_values - min_val) / (max_val - min_val)

            seq_tensor = torch.tensor(seq_values, dtype=torch.float32)
            label_id = 0 if label.lower() == "dot" else 1
            self.samples.append((seq_tensor, label_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        if self.augment:
            # 简单数据增强
            seq = seq + torch.randn(seq.size()) * 0.01
            seq = seq * (1 + random.uniform(-0.05, 0.05))
        return seq, label

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    return padded, lengths, torch.tensor(labels)

# ------------------ Model ------------------
class MorseClassifier(nn.Module):
    def __init__(self, hidden_size=128, num_layers=1, num_classes=2, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0 if num_layers == 1 else dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size*2, num_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x.unsqueeze(-1), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        out = torch.cat((h[-2], h[-1]), dim=1)
        out = self.dropout(out)
        return self.fc(out)

# ------------------ Training / Evaluation ------------------
def train_model(model, loader, criterion, optimizer, device, epochs):
    for e in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x, lengths)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        print(f"Epoch {e+1}/{epochs} | Train Loss={total_loss/len(loader):.4f} | Train Acc={correct/total:.4f}")
    return model

def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            out = model(x, lengths)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    acc = correct / total if total > 0 else 0
    return acc

# ------------------ Main ------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_dataset = MorseDatasetColumn(args.data_csv, augment=True)
    total_len = len(full_dataset)
    test_len = int(0.2 * total_len)
    train_len = total_len - test_len

    train_indices = list(range(train_len))
    test_indices = list(range(train_len, total_len))
    train_dataset = Subset(full_dataset, train_indices)
    test_dataset = Subset(full_dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("=== Training dot/dash model ===")
    model = train_model(model, train_loader, criterion, optimizer, device, args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    model_path = os.path.join(args.save_dir, "dotdash_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"训练完成，模型已保存: {model_path}")

    test_acc = evaluate(model, test_loader, device)
    print(f"测试集准确率: {test_acc:.4f}")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-csv", required=True, help="完整数据 CSV 文件路径")
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    main(args)
