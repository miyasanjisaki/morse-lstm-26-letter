import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import argparse
import os
import random
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence


class MorseDataset(Dataset):
    def __init__(self, csv_path, num_classes=26):
        self.data = pd.read_csv(csv_path, header=None)
        self.samples = []

        for col_idx in range(self.data.shape[1]):
            col = self.data[col_idx].dropna()
            label = col_idx  # 直接用列索引作为 label
            for row in col:
                try:
                    seq = [float(x) for x in str(row).strip().split()]
                    if len(seq) == 0:
                        continue
                    self.samples.append((seq, label))
                except:
                    continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        seq = torch.tensor(seq, dtype=torch.float32)

        noise = torch.randn(seq.size()) * 0.01
        seq = seq + noise
        scale = 1 + random.uniform(-0.05, 0.05)
        seq = seq * scale

        return seq, label

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded, labels, lengths


class MorseClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=256, num_layers=2, num_classes=26, bidirectional=True, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x.unsqueeze(-1), lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        if self.lstm.bidirectional:
            out = torch.cat((h[-2], h[-1]), dim=1)
        else:
            out = h[-1]
        return self.fc(out)


def train_model(model, loader, criterion, optimizer, device, epochs=10, clip_norm=5.0):
    model.train()
    for epoch in range(1, epochs+1):
        total_loss, correct, total = 0, 0, 0
        for x, y, lengths in loader:
            x, y, lengths = x.to(device), y.to(device), lengths.to(device)
            optimizer.zero_grad()
            outputs = model(x, lengths)
            loss = criterion(outputs, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

            optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)

        acc = correct / total
        print(f"Epoch {epoch}/{epochs}, Loss={total_loss/len(loader):.4f}, Acc={acc:.4f}")
    return model

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    letters_dataset = MorseDataset(args.letters_path, num_classes=26)
    letters_loader = DataLoader(
        letters_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    model = MorseClassifier(
        input_size=1,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=26,
        bidirectional=True
    ).to(device)
    state_dict = torch.load(args.pretrained_path, map_location=device)
    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
    model.load_state_dict(filtered_state_dict, strict=False)
    print("已加载点杠预训练参数（忽略 fc 层）")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model = train_model(model, letters_loader, criterion, optimizer, device, epochs=args.finetune_epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir, "letters_finetuned.pth"))
    print("微调完成，模型已保存！")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--letters-path", type=str, required=True, help="A-Z 数据集 CSV 路径")
    parser.add_argument("--pretrained-path", type=str, required=True, help="点杠预训练模型路径")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=20, help="微调阶段训练轮数")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()
    main(args)
