import argparse
import os
import pandas as pd
import torch
import random
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

class MorseDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)
        self.samples = []
        for col in self.data.columns:
            for _, row in self.data[col].dropna().items():
                signal_str = str(row)
                try:
                    values = [float(x) for x in signal_str.strip().split()]
                except:
                    continue
                label = self.data.columns.get_loc(col)  # 列索引作为类别
                self.samples.append((torch.tensor(values, dtype=torch.float32), label))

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
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, num_classes=26, bidirectional=False, dropout=0.1):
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

def train_model(model, dataloader, device, epochs, lr, save_path=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x, lengths, y in dataloader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x, lengths)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)

        acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs}, Loss={total_loss/len(dataloader):.4f}, Acc={acc:.4f}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"模型已保存到 {save_path}")

    return model

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ===== 1. 点杠预训练 =====
    print("\n===== Step 1: 预训练点杠分类 (2类) =====")
    dotdash_dataset = MorseDataset(args.dotdash_path)
    dotdash_loader = DataLoader(dotdash_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model_dotdash = MorseClassifier(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=2,  # 点杠只有两类
        bidirectional=args.bidirectional
    ).to(device)

    model_dotdash = train_model(model_dotdash, dotdash_loader, device, epochs=args.pretrain_epochs, lr=args.lr,
                                save_path=os.path.join(args.save_dir, "dotdash_pretrained.pth"))
    print("\n===== Step 2: 微调字母分类 (26类) =====")
    letters_dataset = MorseDataset(args.data_path)
    letters_loader = DataLoader(letters_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model_letters = MorseClassifier(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=26,  # 26个字母
        bidirectional=args.bidirectional
    ).to(device)

    pretrained_dict = torch.load(os.path.join(args.save_dir, "dotdash_pretrained.pth"))
    model_dict = model_letters.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and "fc" not in k}
    model_dict.update(pretrained_dict)
    model_letters.load_state_dict(model_dict)

    train_model(model_letters, letters_loader, device, epochs=args.epochs, lr=args.lr,
                save_path=os.path.join(args.save_dir, "letters_final.pth"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dotdash-path", type=str, required=True, help="点杠CSV数据路径")
    parser.add_argument("--data-path", type=str, required=True, help="字母CSV数据路径")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()
    main(args)
