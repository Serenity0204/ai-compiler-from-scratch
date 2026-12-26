"""Trains a small GPT that writes Shakespeare one character at a time, and saves its weights.

Usage: python steps/ch19_mini_gpt/train.py --text shakespeare.txt [--steps 6000] [--out models]
The repository already ships the results, so running this is optional. The text (1.1 MB) is
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

The model has the same structure as GPT-2, only smaller: compare CONFIG with GPT-2's
12 layers, 12 heads, width 768, context 1024 and 50,257 tokens.
"""
import argparse
import math
import os
import struct
import time

import torch
from torch import nn
from torch.nn import functional as F

LAYERS, HEADS, WIDTH, CONTEXT = 3, 4, 96, 64


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.up, self.down = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (p.view(b, t, HEADS, -1).transpose(1, 2) for p in self.qkv(self.norm1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, WIDTH)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.down(F.gelu(self.up(self.norm2(x)))))


class MiniGpt(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tokens, self.positions = nn.Embedding(vocab, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                scale = 0.02 / math.sqrt(2 * LAYERS) if name.endswith(("proj.weight", "down.weight")) else 0.02
                nn.init.normal_(p, std=scale)

    def forward(self, ids):
        x = self.tokens(ids) + self.positions.weight[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tokens.weight.T  # the output layer reuses the token table


def save_gpt(path, sizes, eps, approximate, tensors):
    """A tiny binary format: "TGPT", 5 sizes, eps, which Gelu, then all weights as float32.
    Matrices are [outputs, inputs]. The order is the one in gpt_weights.cpp."""
    with open(path, "wb") as f:
        f.write(b"TGPT" + struct.pack("<5if i", *sizes, eps, approximate))
        for t in tensors:
            f.write(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--out", default="models")
    args = p.parse_args()
    torch.manual_seed(0)

    text = open(args.text, encoding="utf-8").read()
    chars = sorted(set(text))
    data = torch.tensor([chars.index(c) for c in text])
    split = len(data) * 9 // 10
    train, valid = data[:split], data[split:]

    def batch(source, n):
        at = torch.randint(len(source) - CONTEXT - 1, (n, 1)) + torch.arange(CONTEXT + 1)
        return source[at][:, :-1], source[at][:, 1:]

    model = MiniGpt(len(chars))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(chars)} characters")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=args.steps, pct_start=0.1)
    start = time.time()
    for step in range(args.steps):
        x, y = batch(train, 48)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            model.eval()
            with torch.no_grad():
                x, y = batch(valid, 256)
                score = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
            model.train()
            print(f"step {step + 1}: train {loss.item():.3f}, validation {score:.3f} ({time.time() - start:.0f}s)", flush=True)

    model.eval()
    tensors = [model.tokens.weight, model.positions.weight]
    for b in model.blocks:
        tensors += [b.norm1.weight, b.norm1.bias, b.qkv.weight, b.qkv.bias, b.proj.weight, b.proj.bias,
                    b.norm2.weight, b.norm2.bias, b.up.weight, b.up.bias, b.down.weight, b.down.bias]
    tensors += [model.norm.weight, model.norm.bias]
    path = os.path.join(args.out, "mini_gpt")
    save_gpt(path + ".tgpt", (len(chars), CONTEXT, WIDTH, HEADS, LAYERS), 1e-5, 0, tensors)
    with open(path + ".vocab", "w", encoding="utf-8", newline="") as f:
        f.write("".join(chars))
    with open(path + ".valid.txt", "w", encoding="utf-8", newline="") as f:  # text the model has never seen
        f.write(text[split:split + 20000])
    with torch.no_grad():  # reference answer for the C++ tests
        model(valid[None, :CONTEXT])[0].numpy().astype("<f4").tofile(path + ".expected.bin")


if __name__ == "__main__":
    main()
