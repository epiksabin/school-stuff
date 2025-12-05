import os
import re
import math
import json
import random
import unicodedata
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchtext.vocab import build_vocab_from_iterator

# -------------------------- Configuration --------------------------
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

DEFAULT_CHECKPOINT_DIR = "checkpoints"
os.makedirs(DEFAULT_CHECKPOINT_DIR, exist_ok=True)

# -=- sample training data (expandable) -=-
data = [
    ("I am so happy today!", "happy"),
    ("I feel really sad now.", "sad"),
    ("This makes me angry!", "angry"),
    ("I am scared of the dark.", "fear"),
    ("من خوشحالم", "happy"),
    ("من خیلی ناراحتم", "sad"),
    ("این مرا عصبانی می‌کند", "angry"),
    ("من از تاریکی می‌ترسم", "fear")
]

emotions = ["happy", "sad", "angry", "fear"]
emotion2idx = {e: i for i, e in enumerate(emotions)}


# -=- text utils -=-
def is_persian_char(ch: str) -> bool:
    return '\u0600' <= ch <= '\u06FF'


def detect_language(text: str) -> str:
    for ch in text:
        if is_persian_char(ch):
            return "persian"
    return "english"


def normalize_farsi(text: str) -> str:
    # simple normalizations for Persian/Arabic script
    text = unicodedata.normalize("NFC", text)
    replacements = {
        '\u064A': '\u06CC',  # Arabic Yeh to Farsi Yeh
        '\u0643': '\u06A9',  # Arabic Kaf to Keheh
        '\u200C': '',         # zero-width non-joiner
        '\u0640': '',         # tatweel
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    lang = detect_language(text)
    if lang == "english":
        return re.findall(r"\b[a-zA-Z']+\b", text.lower())
    else:
        text = normalize_farsi(text)
        return re.findall(r"[\u0600-\u06FF]+", text)


# -=- vocab -=-
def build_vocab(sentences: List[List[str]]):
    # include pad and unk
    vocab = build_vocab_from_iterator(sentences, specials=["<pad>", "<unk>"])
    vocab.set_default_index(vocab["<unk>"])
    return vocab


# -=- dataset -=-
class EmotionDataset(Dataset):
    def __init__(self, examples: List[Tuple[str, str]], vocab, emotion2idx):
        self.examples = examples
        self.vocab = vocab
        self.emotion2idx = emotion2idx

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        sentence, label = self.examples[idx]
        tokens = tokenize(sentence)
        indices = [self.vocab[t] for t in tokens] if tokens else [self.vocab["<unk>"]]
        return torch.tensor(indices, dtype=torch.long), torch.tensor(self.emotion2idx[label], dtype=torch.long)


def collate_fn(batch):
    sentences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sentences], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(sentences, batch_first=True, padding_value=vocab["<pad>"])
    return padded, torch.tensor(labels, dtype=torch.long), lengths


# -=- model (BiLSTM + attention) -=-
class Attention(nn.Module):
    def __init__(self, hidden_dim, bidirectional=True):
        super().__init__()
        mult = 2 if bidirectional else 1
        self.attn = nn.Linear(hidden_dim * mult, hidden_dim * mult)
        self.v = nn.Parameter(torch.rand(hidden_dim * mult))

    def forward(self, outputs, lengths):
        # outputs: (batch, seq_len, hidden*mult)
        energy = torch.tanh(self.attn(outputs))  # (batch, seq_len, hidden*mult)
        energy = energy @ self.v  # (batch, seq_len)
        # mask padding positions
        mask = torch.arange(outputs.size(1), device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        energy.masked_fill_(mask, float('-inf'))
        attn_weights = torch.softmax(energy, dim=1).unsqueeze(1)  # (batch,1,seq_len)
        context = attn_weights @ outputs  # (batch,1,hidden*mult)
        return context.squeeze(1), attn_weights.squeeze(1)


class EmotionLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, pad_idx=0, bidirectional=True, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        self.attention = Attention(hidden_dim, bidirectional=bidirectional)
        mult = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * mult, output_dim)
        )

    def forward(self, x, lengths):
        embedded = self.embedding(x)  # (batch, seq, emb)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        # outputs: (batch, seq_len, hidden*mult)
        context, attn_weights = self.attention(outputs, lengths)
        return self.fc(context), attn_weights


# -=- train and eval -=-
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for X, y, lengths in loader:
        X, y, lengths = X.to(device), y.to(device), lengths.to(device)
        optimizer.zero_grad()
        logits, _ = model(X, lengths)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * X.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += X.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y, lengths in loader:
            X, y, lengths = X.to(device), y.to(device), lengths.to(device)
            logits, _ = model(X, lengths)
            loss = criterion(logits, y)
            running_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += X.size(0)
    return running_loss / total if total else 0.0, correct / total if total else 0.0


def save_checkpoint(model, vocab, path):
    state = {
        'model_state': model.state_dict(),
        'vocab': vocab.get_stoi(),
        'emotions': emotions
    }
    torch.save(state, path)


def load_checkpoint(path, device, embedding_dim=10, hidden_dim=16, bidirectional=True, dropout=0.3):
    state = torch.load(path, map_location=device)
    stoi = state['vocab']
    # rebuild vocab from stoi
    # torchtext's build_vocab_from_iterator expects an iterator; we'll create a small wrapper
    vocab_from_stoi = build_vocab_from_iterator([list(stoi.keys())], specials=["<pad>", "<unk>"])
    # overwrite stoi values using saved mapping
    for token, idx in stoi.items():
        # try to set by accessing underlying vocabulary
        pass
    # fallback: create a mapping object with the same interface
    class SimpleVocab:
        def __init__(self, stoi, pad="<pad>", unk="<unk>"):
            self.stoi = stoi
            self.pad = pad
            self.unk = unk
        def __getitem__(self, key):
            return self.stoi.get(key, self.stoi.get(self.unk, 0))
        def get_stoi(self):
            return self.stoi
    vocab = SimpleVocab(stoi)
    output_dim = len(state.get('emotions', emotions))
    model = EmotionLSTM(len(stoi), embedding_dim, hidden_dim, output_dim, pad_idx=vocab["<pad>"], bidirectional=bidirectional, dropout=dropout)
    model.load_state_dict(state['model_state'])
    model.to(device)
    model.eval()
    return model, vocab


# -=- simple CLI -=-
def build_and_train(train_data, val_data=None, epochs=20, batch_size=4, lr=1e-3, device=None, checkpoint_path=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    sentences = [tokenize(s) for s, _ in train_data]
    global vocab
    vocab = build_vocab(sentences)

    train_ds = EmotionDataset(train_data, vocab, emotion2idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    val_loader = None
    if val_data:
        val_ds = EmotionDataset(val_data, vocab, emotion2idx)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = EmotionLSTM(len(vocab), embedding_dim=50, hidden_dim=64, output_dim=len(emotions), pad_idx=vocab["<pad>"], bidirectional=True)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        else:
            val_loss, val_acc = 0.0, 0.0
        print(f"Epoch {epoch}: Train loss {train_loss:.4f}, acc {train_acc:.3f} | Val loss {val_loss:.4f}, acc {val_acc:.3f}")
        if checkpoint_path:
            # save best model by validation acc when available
            if val_loader is None or val_acc >= best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(model, vocab, checkpoint_path)
    return model, vocab


def predict_sentence(model, vocab, sentence: str, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    tokens = tokenize(sentence)
    indices = [vocab[t] for t in tokens] if tokens else [vocab["<unk>"]]
    tensor = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(device)
    length = torch.tensor([len(indices)], dtype=torch.long).to(device)
    with torch.no_grad():
        logits, attn = model(tensor, length)
        pred = logits.argmax(dim=1).item()
    return emotions[pred], attn.cpu().numpy().tolist()


if __name__ == '__main__': # incase you're wondering. this was developed in my massive python stuff & co. so i added this to avoid accidental silicon frying and importing
    parser = argparse.ArgumentParser(description='Train or run the Emotion LSTM')
    parser.add_argument('--train', action='store_true', help='Train model on sample data')
    parser.add_argument('--predict', type=str, help='Run prediction for a given sentence')
    parser.add_argument('--checkpoint', type=str, default=os.path.join(DEFAULT_CHECKPOINT_DIR, 'best_model.pt'), help='Checkpoint path')
    args = parser.parse_args()

    # small split for demonstration
    if args.train:
        # shuffle and split
        shuffled = data.copy()
        random.shuffle(shuffled)
        split = max(1, int(0.8 * len(shuffled)))
        train_set = shuffled[:split]
        val_set = shuffled[split:]
        print(f"Training on {len(train_set)} samples, validating on {len(val_set)} samples")
        model, vocab = build_and_train(train_set, val_set if val_set else None, epochs=20, batch_size=2, lr=1e-3, checkpoint_path=args.checkpoint)
        print(f"Saved checkpoint to {args.checkpoint}")

    elif args.predict:
        # if checkpoint exists, try loading; otherwise use small model trained in-memory
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if os.path.exists(args.checkpoint):
            print(f"Loading model from {args.checkpoint}")
            model, vocab = load_checkpoint(args.checkpoint, device)
            pred, attn = predict_sentence(model, vocab, args.predict, device=device)
            print(f"Prediction: {pred}")
            print(f"Attention weights: {attn}")
        else:
            print("No checkpoint found; training a small model briefly for the demo...")
            model, vocab = build_and_train(data, epochs=10, batch_size=2)
            pred, attn = predict_sentence(model, vocab, args.predict)
            print(f"Prediction: {pred}")

    else:
        print("No action specified. Use --train to train or --predict 'sentence' to predict.")
