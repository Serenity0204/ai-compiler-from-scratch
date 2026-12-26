"""Trains one attention layer to look things up, and exports it for the C++ side.

Usage: python steps/ch16_attention/train.py [--steps 500] [--out models]
The repository already ships the results, so running this is optional.

The task. Every token either defines a letter ("A3") or asks for one ("A?"):
    A3  D7  B?  B1  D?  A?
For each question, the model must answer the digit defined earlier: D? -> 7, A? -> 3.
B? came before B1, so the right answer there is "not known yet".
"""
import argparse
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch02_import"))
from export import export_tgraph  # noqa: E402

TOKENS = 32          # length of a sequence
LETTERS = DIGITS = 10
FEATURES = LETTERS + DIGITS + 1  # one-hot letter, one-hot digit, "this is a question"
UNKNOWN = 10         # class 0..9: the digit, class 10: not known yet
WIDTH = 32


class Lookup(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(FEATURES, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, UNKNOWN + 1)

    def forward(self, x):
        x = self.embed(x)
        a = F.scaled_dot_product_attention(self.query(x), self.key(x), self.value(x), is_causal=True)
        return self.head(x + self.proj(a))


def make_batch(n):
    """Returns inputs [n, TOKENS, FEATURES] and answers [n, TOKENS]. Answer -1: not a question."""
    digit_of = torch.randint(DIGITS, (n, LETTERS))
    known = torch.zeros(n, LETTERS, dtype=torch.bool)
    x = torch.zeros(n, TOKENS, FEATURES)
    y = torch.full((n, TOKENS), -1)
    row = torch.arange(n)
    for t in range(TOKENS):
        letter = torch.randint(LETTERS, (n,))
        # A letter is defined at most once, so a known letter can only be asked for.
        ask = known[row, letter] | (torch.rand(n) < 0.6)
        digit = digit_of[row, letter]
        x[row, t, letter] = 1
        x[row, t, torch.where(ask, LETTERS + DIGITS, LETTERS + digit)] = 1
        y[:, t] = torch.where(ask, torch.where(known[row, letter], digit, UNKNOWN), -1)
        known[row, letter] |= ~ask
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--out", default="models")
    args = p.parse_args()
    torch.manual_seed(0)

    model = Lookup()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=args.steps)
    for step in range(args.steps):
        x, y = make_batch(128)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}: loss {loss.item():.6f}", flush=True)

    model.eval()
    x, y = make_batch(2000)
    with torch.no_grad():
        right = (model(x).argmax(-1) == y)[y >= 0].float().mean().item()
        print(f"correct answers: {100 * right:.2f}%")
        # Reference inputs and answers for the C++ tests.
        path = os.path.join(args.out, "lookup")
        x[:8].numpy().astype("<f4").tofile(path + ".input.bin")
        model(x[:8]).numpy().astype("<f4").tofile(path + ".expected.bin")
    export_tgraph(model, "lookup", (1, TOKENS, FEATURES), path)


if __name__ == "__main__":
    main()
