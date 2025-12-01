import argparse, os, pandas as pd, torch, torch.nn as nn, random, numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

# ------------------ Dataset ------------------
class MorseDatasetColumn(Dataset):
    def __init__(self, csv_path, num_classes=26, normalize=True, remove_outliers=True, augment=False):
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

            if num_classes == 2:
                label_id = 0 if label.lower() == "dot" else 1
            else:
                label_id = ord(label.upper()) - ord("A")

            self.samples.append((seq_tensor, label_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        if self.augment:
            # 数据增强
            seq = seq + torch.randn(seq.size()) * 0.02  # 高斯噪声
            seq = seq * (1 + random.uniform(-0.05, 0.05))  # 随机缩放
            if random.random() < 0.5:
                shift = random.randint(-3, 3)  # 随机平移
                seq = torch.roll(seq, shifts=shift)
        return seq, label

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    return padded, lengths, torch.tensor(labels)

class MorseClassifier(nn.Module):
    def __init__(self, hidden_size=256, num_layers=1, num_classes=26, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0  # 单层或小层数不适合内部dropout
        )
        self.dropout = nn.Dropout(dropout)  # 最终输出 Dropout
        self.fc = nn.Linear(hidden_size*2, num_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(
            x.unsqueeze(-1), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        out = torch.cat((h[-2], h[-1]), dim=1)
        out = self.dropout(out)
        return self.fc(out)

def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    for e in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x, lengths)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        train_acc = correct / total
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device, verbose=False)

        print(f"Epoch {e+1}/{epochs} "
              f"Train Loss={total_loss/len(train_loader):.4f} Acc={train_acc:.4f} | "
              f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} | "
              f"LR={optimizer.param_groups[0]['lr']:.6f}")
    return model

def evaluate_model(model, loader, criterion, device, verbose=True):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            out = model(x, lengths)
            loss = criterion(out, y)
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    acc = correct / total if total > 0 else 0
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0
    if verbose:
        print(f"=== Eval: loss={avg_loss:.4f} acc={acc:.4f} ===")
    return avg_loss, acc

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dot_dataset = MorseDatasetColumn(args.dotdash_path, num_classes=2, augment=True)
    test_size = max(1, int(0.1 * len(dot_dataset)))
    train_size = len(dot_dataset) - test_size
    train_dataset, test_dataset = random_split(dot_dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers, num_classes=2, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("=== Training dot/dash pretrain ===")
    model = train_model(model, train_loader, val_loader, criterion, optimizer, device, args.pretrain_epochs)
    evaluate_model(model, val_loader, criterion, device)
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir,"dotdash_pretrained.pth"))

    # -------- Letters fine-tune --------
    letter_dataset = MorseDatasetColumn(args.letters_path, num_classes=26, augment=True)
    test_size = max(1, int(0.1 * len(letter_dataset)))
    train_size = len(letter_dataset) - test_size
    train_dataset, test_dataset = random_split(letter_dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers, num_classes=26, dropout=args.dropout).to(device)
    # Load pretrained dot/dash weights (except fc layer)
    pretrained = torch.load(os.path.join(args.save_dir,"dotdash_pretrained.pth"), map_location=device)
    model_dict = model.state_dict()
    pretrained = {k:v for k,v in pretrained.items() if k in model_dict and "fc" not in k}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("=== Finetune 26 letters ===")
    model = train_model(model, train_loader, val_loader, criterion, optimizer, device, args.finetune_epochs)
    evaluate_model(model, val_loader, criterion, device)
    torch.save(model.state_dict(), os.path.join(args.save_dir,"letters_finetuned.pth"))
    print("完成！模型已保存。")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dotdash-path", required=True)
    parser.add_argument("--letters-path", required=True)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=50)
    parser.add_argument("--dropout", type=float, default=0.5)
    args = parser.parse_args()
    main(args)
