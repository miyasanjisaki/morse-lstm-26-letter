import argparse
import os
import pandas as pd
import torch
import torch.nn as nn
import random
import torch

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.model_selection import train_test_split
class MorseDataset(Dataset):
    def __init__(self, csv_path, num_classes=26):
        self.data = pd.read_csv(csv_path)
        self.samples = []
        for i, row in self.data.iterrows():
            label = row[0]
            seq = row[1:].dropna().values.astype(float).tolist()
            seq_tensor = torch.tensor(seq, dtype=torch.float32)
            if num_classes == 2:  # 点杠数据集
                label_id = 0 if str(label).lower() == "dot" else 1
            else:

                label = str(label).strip()[-1].upper()
                label_id = ord(label) - ord('A')

            self.samples.append((seq_tensor, label_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        noise = torch.randn(seq.size()) * 0.01
        seq = seq + noise
        scale = 1 + random.uniform(-0.05, 0.05)
        seq = seq * scale

        return seq, label


def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    labels = torch.tensor(labels)
    return padded, lengths, labels
class MorseClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, num_classes=26, bidirectional=True, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x.unsqueeze(-1), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        if self.lstm.bidirectional:
            out = torch.cat((h[-2], h[-1]), dim=1)
        else:
            out = h[-1]
        return self.fc(out)
def train_model(model, dataloader, criterion, optimizer, device, epochs=20):
    model.train()
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for x, lengths, y in dataloader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x, lengths)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}/{epochs}, Loss={total_loss/len(dataloader):.4f}, Acc={acc:.4f}")
    return model


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("===== Step 1: 训练点杠 (dot/dash) =====")
    dotdash_dataset = MorseDataset(args.dotdash_path, num_classes=2)
    train_loader = DataLoader(dotdash_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers,
                            num_classes=2, bidirectional=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model = train_model(model, train_loader, criterion, optimizer, device, epochs=args.pretrain_epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir, "dotdash_pretrained.pth"))
    print("点杠模型已保存！")

    print("\n===== Step 2: 微调 26 字母分类 =====")
    letters_dataset = MorseDataset(args.letters_path, num_classes=26)
    train_loader = DataLoader(letters_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers,
                            num_classes=26, bidirectional=True).to(device)

    pretrained_dict = torch.load(os.path.join(args.save_dir, "dotdash_pretrained.pth"), map_location=device)
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and "fc" not in k}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model = train_model(model, train_loader, criterion, optimizer, device, epochs=args.finetune_epochs)

    torch.save(model.state_dict(), os.path.join(args.save_dir, "letters_finetuned.pth"))
    print("最终模型已保存！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dotdash-path", type=str, required=True, help="点杠 CSV 数据文件")
    parser.add_argument("--letters-path", type=str, required=True, help="26 字母 CSV 数据文件")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()
    main(args)
