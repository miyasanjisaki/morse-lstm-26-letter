import argparse, os, pandas as pd, torch, torch.nn as nn, random
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

class MorseDatasetColumn(Dataset):
    def __init__(self, csv_path, num_classes=26):
        self.data = pd.read_csv(csv_path, header=None)
        self.samples = []
        for col in self.data.columns:
            label = str(self.data[col].iloc[0]).strip()
            seq_values = self.data[col].iloc[1:].dropna().values
            seq = []
            for val in seq_values:
                try: seq.append(float(val))
                except ValueError: continue
            seq_tensor = torch.tensor(seq, dtype=torch.float32)
            if num_classes == 2:
                label_id = 0 if label.lower()=="dot" else 1
            else:
                label_id = ord(label.upper()) - ord("A")
            self.samples.append((seq_tensor, label_id))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        seq = seq + torch.randn(seq.size())*0.01
        seq = seq * (1 + random.uniform(-0.05,0.05))
        return seq, label

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    return padded, lengths, torch.tensor(labels)

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size*2, hidden_size)
        self.v = nn.Parameter(torch.rand(hidden_size))
    def forward(self, outputs, lengths):
        # outputs: [B, T, 2H]
        energy = torch.tanh(self.attn(outputs))   # [B, T, H]
        energy = energy @ self.v                  # [B, T]
        # mask padding
        mask = torch.arange(outputs.size(1), device=lengths.device)[None,:] < lengths[:,None]
        energy[~mask] = -1e9
        attn_weights = torch.softmax(energy, dim=1) # [B, T]
        context = (outputs * attn_weights.unsqueeze(-1)).sum(dim=1) # [B, 2H]
        return context

class MorseClassifier(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2, num_classes=26):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.attn = Attention(hidden_size)
        self.fc = nn.Linear(hidden_size*2, num_classes)
    def forward(self, x, lengths):
        packed = pack_padded_sequence(x.unsqueeze(-1), lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        context = self.attn(outputs, lengths)
        return self.fc(context)

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs):
    for e in range(epochs):
        model.train()
        total_loss, correct, total = 0,0,0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x, lengths)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1)==y).sum().item()
            total += y.size(0)
        train_acc = correct/total

        # 验证
        model.eval()
        val_correct, val_total, val_loss = 0,0,0
        with torch.no_grad():
            for x, lengths, y in val_loader:
                x, lengths, y = x.to(device), lengths.to(device), y.to(device)
                out = model(x, lengths)
                loss = criterion(out, y)
                val_loss += loss.item()
                val_correct += (out.argmax(1)==y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct/val_total
        scheduler.step(val_loss)

        print(f"Epoch {e+1}/{epochs} "
              f"train_loss={total_loss/len(train_loader):.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss/len(val_loader):.4f} val_acc={val_acc:.4f}")
    return model
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step1: dot/dash
    dot_dataset = MorseDatasetColumn(args.dotdash_path, num_classes=2)
    n_train = int(len(dot_dataset)*0.8)
    n_val = len(dot_dataset) - n_train
    dot_train, dot_val = random_split(dot_dataset, [n_train,n_val])
    train_loader = DataLoader(dot_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(dot_val, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    print("=== Training dot/dash pretrain ===")
    model = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, args.pretrain_epochs)
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir,"dotdash_pretrained.pth"))

    letter_dataset = MorseDatasetColumn(args.letters_path, num_classes=26)
    n_train = int(len(letter_dataset)*0.8)
    n_val = len(letter_dataset) - n_train
    letter_train, letter_val = random_split(letter_dataset, [n_train,n_val])
    train_loader = DataLoader(letter_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(letter_val, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    model = MorseClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers, num_classes=26).to(device)
    pretrained = torch.load(os.path.join(args.save_dir,"dotdash_pretrained.pth"), map_location=device)
    model_dict = model.state_dict()
    pretrained = {k:v for k,v in pretrained.items() if k in model_dict and "fc" not in k}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    print("=== Finetune 26 letters ===")
    model = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, args.finetune_epochs)
    torch.save(model.state_dict(), os.path.join(args.save_dir,"letters_finetuned.pth"))
    print("完成！模型已保存。")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dotdash-path", required=True)
    parser.add_argument("--letters-path", required=True)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    args = parser.parse_args()
    main(args)
