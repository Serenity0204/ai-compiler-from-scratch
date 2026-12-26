"""Downloads GPT-2 small (124M parameters, OpenAI 2019) and writes models/gpt2/.

    python3 steps/ch21_gpt2/download.py

Needs numpy and about 1.1 GB of disk space. PyTorch is not needed.
"""
import argparse
import hashlib
import os
import struct
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import old_checkpoint

GPT2 = "https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-pytorch_model.bin"
# Wikipedia articles (CC BY-SA), to calibrate and to test the quantized model in chapter 22.
WIKITEXT = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
FILES = {  # name: (where from, SHA-256 checksum)
    "pytorch_model.bin": (GPT2, "7c5d3f4b8b76583b422fcb9189ad6c89d5d97a094541ce8932dce3ecabde1421"),
    "wikitext_valid.txt": (WIKITEXT + "valid.txt", "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8"),
    "wikitext_test.txt": (WIKITEXT + "test.txt", "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0"),
}


def fetch(name, folder):
    url, expected = FILES[name]
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print("downloading", name)

        def progress(blocks, size, total):
            print(f"\r  {min(blocks * size, total) / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)

        urllib.request.urlretrieve(url, path + ".part", progress)
        print()
        os.replace(path + ".part", path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        sys.exit(f"{path} is damaged or has changed (wrong checksum). Delete it and try again.")
    return path


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(root, "models", "gpt2"))
    folder = parser.parse_args().out
    os.makedirs(folder, exist_ok=True)
    files = {name: fetch(name, folder) for name in FILES}
    w = old_checkpoint.load(files["pytorch_model.bin"])

    # The format of train.py in chapter 19. GPT-2 stores its matrices as [in, out]; we want [out, in].
    vocab, width = w["wte.weight"].shape
    context, layers, heads = w["wpe.weight"].shape[0], 12, 12
    names = ["wte.weight", "wpe.weight"]
    for i in range(layers):
        for part in ["ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj"]:
            names += [f"h.{i}.{part}.weight", f"h.{i}.{part}.bias"]
    names += ["ln_f.weight", "ln_f.bias"]
    path = os.path.join(folder, "gpt2.tgpt")
    count = 0
    with open(path + ".part", "wb") as f:
        f.write(b"TGPT" + struct.pack("<5i f i", vocab, context, width, heads, layers, 1e-5, 1))
        for name in names:
            x = w[name].T if ".c_" in name and name.endswith(".weight") else w[name]
            f.write(np.ascontiguousarray(x, "<f4").tobytes())
            count += x.size
    os.replace(path + ".part", path)
    print(f"wrote {os.path.normpath(path)}: {count:,} parameters")


if __name__ == "__main__":
    main()
