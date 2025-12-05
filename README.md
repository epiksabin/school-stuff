# Emotion Detection & Text Generation Project

This project contains two advanced PyTorch models:
1. **LSTM.py** – Bilingual emotion classifier with BiLSTM + attention
2. **tidkt.py** – MiniGPT text generation model trained on large datasets

---

## Setup

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

**Dependencies:**
- `torch>=1.8.0` – PyTorch deep learning framework
- `torchtext>=0.9.0` – NLP utilities and vocabulary tools

### 2. (Optional) GPU Support

For faster training with CUDA:
```powershell
pip install torch torchcuda  # adjust based on your CUDA version
```

---

## LSTM.py – Emotion Detection

### Overview
A **bilingual emotion classifier** that detects sentiment in English and Persian text.

**Features:**
- ✅ Bilingual support (English & Persian)
- ✅ Bidirectional LSTM with multi-head attention
- ✅ Automatic device detection (GPU/CPU)
- ✅ Checkpoint save/load
- ✅ Train/validation split

**Emotions:** `happy`, `sad`, `angry`, `fear`

### Quick Start

#### Train a Model
```powershell
python LSTM.py --train --checkpoint checkpoints/best_model.pt
```

**Output:**
```
Training on 6 samples, validating on 2 samples
Epoch 1: Train loss 1.3821, acc 0.500 | Val loss 1.2341, acc 0.500
Epoch 2: Train loss 1.1234, acc 0.667 | Val loss 0.9876, acc 1.000
...
Saved checkpoint to checkpoints/best_model.pt
```

#### Predict on New Sentences

**English:**
```powershell
python LSTM.py --predict "I am feeling excited!" --checkpoint checkpoints/best_model.pt
```

**Persian:**
```powershell
python LSTM.py --predict "من خیلی خوشحالم" --checkpoint checkpoints/best_model.pt
```

**Output:**
```
Loading model from checkpoints/best_model.pt
Prediction: happy
Attention weights: [0.15, 0.25, 0.35, 0.25]
```

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--train` | flag | N/A | Train model on sample data and save checkpoint |
| `--predict TEXT` | string | N/A | Predict emotion for given sentence |
| `--checkpoint PATH` | string | `checkpoints/best_model.pt` | Path to checkpoint file |

### Model Architecture

```
Input (sentence)
    ↓
Tokenization + Normalization
    ↓
Embedding (50D)
    ↓
Bidirectional LSTM (hidden=64)
    ↓
Attention Layer (masking + softmax)
    ↓
Fully Connected (→ 4 emotions)
    ↓
Output (emotion class)
```

### Expand Training Data

Edit the `data` list in `LSTM.py`:

```python
data = [
    ("I am so happy today!", "happy"),
    ("I feel really sad now.", "sad"),
    ("I love this!", "happy"),
    ("من خوشحالم", "happy"),
    # ...
]
```

Then train:
```powershell
python LSTM.py --train
```

---

## tidkt.py – Text Generation (MiniGPT)

### Overview
A **transformer-based text generator** (MiniGPT) that learns to generate text byte-by-byte from large datasets.

**Features:**
- ✅ Transformer architecture (multi-head attention)
- ✅ Chunked streaming dataset (memory-efficient for large files)
- ✅ Automatic checkpointing every epoch
- ✅ Multi-GPU support (DataParallel)
- ✅ Gradient clipping & mixed precision (AMP)
- ✅ Interactive chat after training

### Quick Start

#### 1. Prepare Training Data

Download the TinyChat dataset (recommended):
```powershell
# manual download from https://huggingface.co/datasets/starhopp3r/TinyChat
# or use any `.txt` file (e.g., `tinychat.txt`)
```

**Minimum file size:** ~1 MB (for meaningful training)

#### 2. Train the Model
```powershell
python tidkt.py --file tinychat.txt --epochs 5 --batch_size 64
```

**Output:**
```
Using device: cuda
CUDA devices available: 1
Epoch 1/5, Steps: 150, Avg Loss: 4.3421
Saved checkpoint: checkpoints/ckpt_epoch1.pt
Epoch 2/5, Steps: 150, Avg Loss: 3.8765
Saved checkpoint: checkpoints/ckpt_epoch2.pt
...
Mini GPT Chatbot ready! Type 'quit' to exit.

You: hello, how are you?
Bot: hello, i'm doing well, thanks for asking...
```

#### 3. Resume Training
```powershell
python tidkt.py --file tinychat.txt --resume checkpoints/ckpt_epoch3.pt --epochs 10
```

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--file PATH` | string | `tinychat.txt` | Path to training text file |
| `--epochs N` | int | `5` | Number of training epochs |
| `--batch_size N` | int | `64` | Batch size for training |
| `--seq_len N` | int | `32` | Sequence length for context window |
| `--chunk_size BYTES` | int | `1048576` | Bytes to read per file chunk |
| `--checkpoint_dir DIR` | string | `checkpoints` | Directory to save checkpoints |
| `--resume PATH` | string | None | Path to checkpoint to resume from |
| `--save_every_epochs N` | int | `1` | Save checkpoint every N epochs |
| `--max_steps_per_epoch N` | int | None | Limit steps per epoch (for debugging) |
| `--num_workers N` | int | `0` | DataLoader workers (0 for no parallel I/O) |

### Model Architecture

```
Input (sequence of bytes: 0-255)
|   ↓
Token Embedding (64D)
|   ↓
Positional Encoding
|   ↓
Transformer Blocks (×2)
| |- Multi-Head Attention
| |- Layer Norm
| |- Feed-Forward
| \- Layer Norm
|   ↓
Linear Output (→ 256 vocab classes)
|   ↓
Logits (next token prediction)
```

### Hyperparameters

```python
vocab_size = 256       # byte-level vocabulary
embedding_dim = 64     # embedding dimension
num_heads = 4          # attention heads
hidden_dim = 128       # FFN hidden dimension
seq_len = 32           # context window
num_layers = 2         # transformer blocks
batch_size = 64        # batch size
epochs = 5             # training epochs
```

Adjust in `tidkt.py` or via CLI args for tuning.

### Interactive Chat

After training completes, the model enters interactive mode:

```
Mini GPT Chatbot ready! Type 'quit' to exit.

You: what is machine learning?
Bot: machine learning is a field of artificial intelligence that focuses on...

You: tell me a joke
Bot: why did the neural network go to school? to improve its...

You: quit
Bot: Bye!
```

**Note:** Quality depends heavily on training data size and quality.

### Generate Text Programmatically

```python
from tidkt import MiniGPT, generate_text
import torch

# load a checkpoint
model = MiniGPT(vocab_size=256, embedding_dim=64, num_heads=4, hidden_dim=128, num_layers=2)
checkpoint = torch.load('checkpoints/ckpt_epoch5.pt')
model.load_state_dict(checkpoint['model_state'])
model.eval()

# generate
text = generate_text(model, seed_text="Once upon a time", max_len=200)
print(text)
```

### Training Tips

1. **Large Datasets:** Use datasets > 10 MB for better quality
   - Download from: https://huggingface.co/datasets/starhopp3r/TinyChat
   - Or combine multiple `.txt` files

2. **Multi-GPU Training:**
   ```powershell
   # automatically uses all available GPUs
   python tidkt.py --file large_dataset.txt --batch_size 128
   ```

3. **Gradient Clipping:** Already enabled (clip_grad_norm=1.0)

4. **Mixed Precision:** Automatically enabled on CUDA for speed

5. **Resume After Interrupt:**
   ```powershell
   # if training crashes, resume from last checkpoint
   python tidkt.py --file tinychat.txt --resume checkpoints/ckpt_epoch3.pt --epochs 10
   ```

---

## Future Projects

- An AI that reads code files and detects if it's human-generated, AI-assisted, or fully AI-generated
