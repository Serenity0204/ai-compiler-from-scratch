"""Trains the tiny GPT of chapter 15 and writes its weights as readable text.

Usage: python steps/ch15_transformer/train.py [--steps 1500] [--out models]
The repository already ships the results, so running this is optional.

The architecture is that of GPT-2, only much smaller: 16 words instead of 50257,
vectors of 8 numbers instead of 768, 2 blocks instead of 12.
"""
import argparse
import os
import random

import torch
from torch import nn
from torch.nn import functional as F

WORDS = ["今天", "明天", "天气", "很", "好", "冷", "热", "下雨", "出太阳",
         "我", "想", "喝", "热汤", "冰水", "，", "。"]
VOCAB, CONTEXT, WIDTH, HEADS, LAYERS = len(WORDS), 12, 8, 2, 2


def make_sentence():
    """The weather decides everything that follows, so the model has to look back."""
    day = random.choice(["今天", "明天"])
    if random.random() < 0.4:  # nothing is known about the weather: mostly it is good
        return [day, "天气", "很", random.choices(["好", "热", "冷"], [6, 2, 2])[0], "。"]
    sky, feeling, drink = random.choice([("下雨", "冷", "热汤"), ("出太阳", "热", "冰水")])
    return [day, sky, "，", "天气", "很", feeling, "，", "我", "想", "喝", drink, "。"]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH, 4 * WIDTH)
        self.down = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        batch, tokens, _ = x.shape
        q, k, v = [m.view(batch, tokens, HEADS, -1).transpose(1, 2)
                   for m in self.qkv(self.norm1(x)).split(WIDTH, dim=2)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(batch, tokens, WIDTH))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class TinyGpt(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tok.weight.T  # the output layer reuses the embedding table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--out", default="models")
    args = p.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    id_of = {w: i for i, w in enumerate(WORDS)}

    model = TinyGpt()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=args.steps)
    for step in range(args.steps):
        ids = torch.zeros(128, CONTEXT, dtype=torch.long)
        want = torch.full((128, CONTEXT), -1)
        for row in range(128):
            s = [id_of[w] for w in make_sentence()]
            ids[row, :len(s)] = torch.tensor(s)
            want[row, :len(s) - 1] = torch.tensor(s[1:])  # the target is simply the next word
        loss = F.cross_entropy(model(ids).flatten(0, 1), want.flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 300 == 0:
            print(f"step {step + 1}: loss {loss.item():.4f}", flush=True)

    model.eval()
    with torch.no_grad(), open(os.path.join(args.out, "tiny_gpt.txt"), "w", encoding="utf-8") as f:
        f.write(f"words {VOCAB} {' '.join(WORDS)}\n")
        f.write(f"context {CONTEXT} width {WIDTH} heads {HEADS} layers {LAYERS}\n")
        for name, w in model.named_parameters():
            w = w.reshape(-1, w.shape[-1])  # a bias becomes a matrix with one row
            f.write(f"{name} {w.shape[0]} {w.shape[1]}\n")
            for row in w:
                f.write(" ".join(f"{v:.6g}" for v in row.tolist()) + "\n")
        # Reference scores for the C++ test.
        for text in (["今天", "天气", "很"], ["今天", "下雨", "，", "天气", "很"], ["明天", "出太阳", "，", "天气", "很"]):
            scores = model(torch.tensor([[id_of[w] for w in text]]))[0, -1]
            best = torch.softmax(scores, 0).topk(3)
            print("".join(text), [(WORDS[i], round(v, 3)) for v, i in zip(best.values.tolist(), best.indices.tolist())])
            f.write(f"expect {len(text)} {' '.join(text)} {' '.join(f'{v:.6g}' for v in scores.tolist())}\n")
    print(sum(w.numel() for w in model.parameters()), "parameters")


if __name__ == "__main__":
    main()
