import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, IterableDataset

"""
    for this project, its better to use tinychat training dataset. see https://huggingface.co/datasets/starhopp3r/TinyChat
"""

# -=- hyperparameters -=-
vocab_size = 256       # byte-level vocab (0-255)
embedding_dim = 64
num_heads = 4
hidden_dim = 128
seq_len = 32
num_layers = 2
batch_size = 64
epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -=- dataset -=-
class ChunkCharDataset(IterableDataset):

    def __init__(self, file_path, seq_len=seq_len, chunk_size=1024*1024):
        self.file_path = file_path
        self.seq_len = seq_len
        self.chunk_size = chunk_size

    def __iter__(self):
        buffer = bytearray()
        with open(self.file_path, 'rb') as f:
            while True:
                chunk = f.read(self.chunk_size)
                if not chunk:
                    break
                buffer.extend(chunk)

                # produce all full seq examples from buffer
                max_start = len(buffer) - self.seq_len - 1
                start = 0
                while start <= max_start:
                    x_bytes = buffer[start:start+self.seq_len]
                    y_bytes = buffer[start+1:start+1+self.seq_len]
                    x = torch.tensor(list(x_bytes), dtype=torch.long)
                    y = torch.tensor(list(y_bytes), dtype=torch.long)
                    yield x, y
                    start += 1

                # keep the tail that may form the beginning of the next examples
                # this keeps at most seq_len bytes
                if start < len(buffer):
                    buffer = buffer[start:]
                else:
                    buffer = bytearray()

        # end of file: nothing more to yield (we avoid partial sequences)

# -=- transformer block -=-
class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x.transpose(0,1)  # [seq_len, batch, embedding_dim]
        attn_out, _ = self.attn(x, x, x)
        x = self.ln1(x + attn_out)
        ff_out = self.ff(x)
        x = self.ln2(x + ff_out)
        return x.transpose(0,1)

# -=- miniGPT -=-
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding = nn.Parameter(torch.randn(seq_len, embedding_dim))
        self.layers = nn.ModuleList([TransformerBlock(embedding_dim, num_heads, hidden_dim) 
                                     for _ in range(num_layers)])
        self.fc_out = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        pos = self.pos_embedding[:x.size(1), :].unsqueeze(0)
        x = self.token_embedding(x) + pos
        for layer in self.layers:
            x = layer(x)
        logits = self.fc_out(x)
        return logits

# -=- training -=-
def train(model, dataloader, epochs, max_steps_per_epoch=None, lr=1e-3, clip_grad_norm=1.0):
    """
    train the model.

    this function can accept pre-created optimizer and scaler via attributes on the
    model object (set in `__main__`) or will create them if not present. checkpointing
    is handled externally by callers (see `save_checkpoint`).
    """
    # create optimizer/criterion/scaler if not provided
    if not hasattr(model, '_optimizer'):
        model._optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer = model._optimizer
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == 'cuda'
    if not hasattr(model, '_scaler'):
        model._scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler = model._scaler

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        steps = 0
        try:
            for x, y in dataloader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                scaler.scale(loss).backward()
                # gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                steps += 1
                if max_steps_per_epoch and steps >= max_steps_per_epoch:
                    break

        except KeyboardInterrupt:
            print("Training interrupted by user.")
            break

        avg_loss = total_loss / max(1, steps)
        print(f"Epoch {epoch+1}/{epochs}, Steps: {steps}, Avg Loss: {avg_loss:.4f}")

# -=- text gen -=-
def generate_text(model, seed_text, max_len=100):
    model.eval()
    # operate on bytes to guarantee values in 0-255
    seed_bytes = seed_text.encode('utf-8', errors='replace')
    generated = list(seed_bytes)
    with torch.no_grad():
        for _ in range(max_len):
            seq = generated[-seq_len:]
            # pad left with zeros if shorter than seq_len
            if len(seq) < seq_len:
                pad = [0] * (seq_len - len(seq))
                seq = pad + seq
            x = torch.tensor([seq], dtype=torch.long).to(device)
            logits = model(x)
            next_token = torch.argmax(logits[0, -1]).item()
            generated.append(next_token)

    out_bytes = bytes([g % 256 for g in generated])
    return out_bytes.decode('utf-8', errors='replace')


def save_checkpoint(path, model, optimizer=None, scaler=None, epoch=0):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    state = {
        'epoch': epoch,
        'model_state': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
    }
    if optimizer is not None:
        state['optimizer_state'] = optimizer.state_dict()
    if scaler is not None:
        try:
            state['scaler_state'] = scaler.state_dict()
        except Exception:
            # older PyTorch may not support scaler.state_dict()
            state['scaler_state'] = None
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location=None):
    if map_location is None:
        map_location = device
    state = torch.load(path, map_location=map_location)
    model_state = state.get('model_state')
    if model_state is not None:
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(model_state)
        else:
            model.load_state_dict(model_state)
    if optimizer is not None and 'optimizer_state' in state:
        optimizer.load_state_dict(state['optimizer_state'])
    if scaler is not None and 'scaler_state' in state and state['scaler_state'] is not None:
        try:
            scaler.load_state_dict(state['scaler_state'])
        except Exception:
            pass
    return state.get('epoch', 0)

# -=- main -=-
def main():
    parser = argparse.ArgumentParser(description="Train MiniGPT on a large text file with chunked streaming and checkpointing.")
    parser.add_argument('--file', type=str, default='tinychat.txt') # #!# WARNING #!# eithr include your own training set or use the one from https://huggingface.co/datasets/starhopp3r/TinyChat
    parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--batch_size', type=int, default=batch_size)
    parser.add_argument('--seq_len', type=int, default=seq_len)
    parser.add_argument('--chunk_size', type=int, default=1024*1024, help='bytes to read per chunk')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--resume', type=str, default=None, help='path to checkpoint to resume from')
    parser.add_argument('--save_every_epochs', type=int, default=1)
    parser.add_argument('--max_steps_per_epoch', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=0)
    args = parser.parse_args()

    # apply CLI values
    seq_len = args.seq_len
    batch_size = args.batch_size
    chunk_size = args.chunk_size

    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"CUDA devices available: {torch.cuda.device_count()}")

    dataset = ChunkCharDataset(args.file, seq_len=seq_len, chunk_size=chunk_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=args.num_workers)

    model = MiniGPT(vocab_size, embedding_dim, num_heads, hidden_dim, num_layers).to(device)

    # if multiple GPUs are available, wrap in DataParallel for simple multi-GPU usage
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print("Wrapped model in DataParallel")

    # attach optimizer and scaler to model so train() can reuse them and they can be checkpointed
    model._optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model._scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    start_epoch = 0
    if args.resume:
        ckpt_path = args.resume
        if os.path.isfile(ckpt_path):
            print(f"Loading checkpoint from {ckpt_path}")
            start_epoch = load_checkpoint(ckpt_path, model, optimizer=model._optimizer, scaler=model._scaler, map_location=device)
            print(f"Resumed from epoch {start_epoch}")
        else:
            print(f"Checkpoint {ckpt_path} not found, starting from scratch.")

    # training loop with checkpointing
    for epoch_idx in range(start_epoch, args.epochs):
        train(model, dataloader, epochs=1, max_steps_per_epoch=args.max_steps_per_epoch)

        # save checkpoint
        epoch_num = epoch_idx + 1
        ckpt_name = os.path.join(args.checkpoint_dir, f'ckpt_epoch{epoch_num}.pt')
        save_checkpoint(ckpt_name, model, optimizer=model._optimizer, scaler=model._scaler, epoch=epoch_num)
        print(f"Saved checkpoint: {ckpt_name}")

    # interactive chat after training
    print("Mini GPT Chatbot ready! Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break
        if user_input.lower() == "quit":
            print("Bot: Bye!")
            break
        prompt = user_input
        response = generate_text(model, prompt, max_len=100)
        print("Bot:", response[len(prompt):])

main()
