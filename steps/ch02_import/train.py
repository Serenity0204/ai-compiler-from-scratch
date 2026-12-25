"""Trains the demo models on MNIST and exports everything the C++ side needs.

Usage: python steps/ch02_import/train.py --mnist DIR [--epochs 3] [--out models]
DIR must contain the four original *-ubyte.gz files.
The repository already ships the results, so running this is optional.
"""
import argparse
import gzip
import os
import struct
import time

import numpy as np
import torch
from torch import nn

from export import export_tgraph
from models import MODELS


def read_idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = struct.unpack(f">{ndim}I", raw[4:4 + 4 * ndim])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def write_idx(path, array):
    with open(path, "wb") as f:
        f.write(bytes([0, 0, 8, array.ndim]) + struct.pack(f">{array.ndim}I", *array.shape))
        f.write(array.tobytes())


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        hits = sum((model(x[i:i + 500]).argmax(1) == y[i:i + 500]).sum().item() for i in range(0, len(x), 500))
    return hits / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--out", default="models")
    args = p.parse_args()
    torch.manual_seed(0)

    train_x = read_idx(f"{args.mnist}/train-images-idx3-ubyte.gz")
    train_y = read_idx(f"{args.mnist}/train-labels-idx1-ubyte.gz")
    test_x = read_idx(f"{args.mnist}/t10k-images-idx3-ubyte.gz")
    test_y = read_idx(f"{args.mnist}/t10k-labels-idx1-ubyte.gz")

    def images(a):
        return torch.from_numpy(a.astype(np.float32) / 255.0).unsqueeze(1)

    x, y = images(train_x), torch.from_numpy(train_y.astype(np.int64))
    tx, ty = images(test_x), torch.from_numpy(test_y.astype(np.int64))

    data = os.path.join(args.out, "data")
    os.makedirs(data, exist_ok=True)
    write_idx(f"{data}/calib-images.idx", train_x[:64])   # for quantization
    write_idx(f"{data}/test-images.idx", test_x[:200])    # small demo set
    write_idx(f"{data}/test-labels.idx", test_y[:200])

    for name, cls in MODELS.items():
        model = cls()
        steps = args.epochs * (len(x) // 128)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=steps)
        t0 = time.time()
        for _ in range(args.epochs):
            model.train()
            order = torch.randperm(len(x))
            for i in range(len(x) // 128):
                idx = order[i * 128:(i + 1) * 128]
                # The model ends with Softmax, so the loss is the NLL of its logarithm.
                loss = nn.functional.nll_loss(torch.log(model(x[idx]) + 1e-9), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        print(f"{name}: test accuracy {accuracy(model, tx, ty):.4f} ({time.time() - t0:.0f}s)", flush=True)
        export_tgraph(model, name, (1, 1, 28, 28), os.path.join(args.out, name))
        with torch.no_grad():  # reference answers for the C++ tests
            model.eval()(tx[:8]).numpy().astype("<f4").tofile(os.path.join(args.out, f"{name}.expected.bin"))


if __name__ == "__main__":
    main()
