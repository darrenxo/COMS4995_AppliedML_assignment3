import os
import math
import random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from tokenizer import bpe, encode, decode
from model import TinyLM
from pathlib import Path

def create_dataloaders(token_ids, seq_len=50, stride=1, batch_size=32):
    xs, ys = [], []
    for i in range(0, len(token_ids) - seq_len, stride):
        chunk = token_ids[i:i + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)
    split_idx = int(0.8 * len(X))
    X_train, Y_train = X[:split_idx], Y[:split_idx]
    X_val, Y_val = X[split_idx:], Y[split_idx:]
    train_loader = DataLoader(
        TensorDataset(X_train, Y_train),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val, Y_val),
        batch_size=batch_size,
        shuffle=False
    )
    return train_loader, val_loader, X_val, Y_val

def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_items = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            _, loss = model(xb, yb)
            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_items += bs

    avg_loss = total_loss / total_items
    ppl = math.exp(avg_loss)
    return avg_loss, ppl

def generate(model, prompt_ids, seq_len, device, max_new_tokens=50):
    model.eval()
    ids = prompt_ids[:]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor(ids[-seq_len:], dtype=torch.long, device=device).unsqueeze(0)
            logits, _ = model(x)
            next_id = torch.argmax(logits[0, -1]).item()
            ids.append(next_id)

    return ids

def main():
    os.makedirs("outputs", exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    text = Path("data/corpus.txt").read_text(encoding="utf-8")
    merges, stoi, itos = bpe(text)
    token_ids = encode(text, merges, stoi)
    print("Vocab size:", len(stoi))
    print("Number of token ids:", len(token_ids))

    train_loader, val_loader, X_val, Y_val = create_dataloaders(
        token_ids=token_ids,
        seq_len=50,
        stride=1,
        batch_size=32
    )

    model = TinyLM(
        vocab_size=len(stoi),
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ffn=256,
        max_len=50,
        dropout=0.1
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    train_losses = []
    val_losses = []
    val_ppls = []

    for epoch in range(15):
        model.train()
        total_loss = 0.0
        total_items = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            _, loss = model(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_items += bs

        train_loss = total_loss / total_items
        val_loss, val_ppl = evaluate(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ppls.append(val_ppl)

        print(
            f"Epoch {epoch+1}/15 | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}"
        )

    with open("outputs/metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"Final train loss: {train_losses[-1]:.4f}\n")
        f.write(f"Final val loss: {val_losses[-1]:.4f}\n")
        f.write(f"Final val perplexity: {val_ppls[-1]:.4f}\n")

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=200)
    plt.close()

    model.eval()
    sample_x = X_val[0].unsqueeze(0).to(device)
    sample_y = Y_val[0].unsqueeze(0).to(device)
    with torch.no_grad():
        _, _, attn_maps = model(sample_x, sample_y, return_attn=True)
    attn = attn_maps[0][0, 0].cpu().numpy()

    plt.figure(figsize=(7, 6))
    plt.imshow(attn, aspect="auto")
    plt.colorbar()
    plt.title("Attention Heatmap - Layer 0 Head 0")
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")
    plt.tight_layout()
    plt.savefig("outputs/attention_layer0_head0.png", dpi=200)
    plt.close()

    init_ids = X_val[0,:10].tolist()
    generated_ids = generate(model, init_ids, 50, device, max_new_tokens=60)
    generated_text = decode(generated_ids, itos)
    with open("outputs/sample_generation.txt", "w", encoding="utf-8") as f:
        f.write(generated_text)
    print("Sample generated text saved in outputs/sample_generation.txt")

if __name__ == "__main__":
    main()