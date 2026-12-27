"""Reads the tensors of an old PyTorch checkpoint without running any code from the file."""
import collections
import pickle

import numpy as np

TYPES = {"FloatStorage": "<f4", "ByteStorage": "u1"}


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, strides, *rest: (storage, offset, shape, strides)
        if module == "torch" and name in TYPES:
            return name
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

    def persistent_load(self, pid):
        return pid[1], pid[2]  # element type, storage key


def load(path):
    with open(path, "rb") as f:
        for _ in range(3):  # magic number, protocol version, system information
            _Reader(f).load()
        tensors = _Reader(f).load()
        keys = _Reader(f).load()
        kind = {storage[1]: TYPES[storage[0]] for storage, *_ in tensors.values()}
        data = {}
        for key in keys:
            count = int(np.frombuffer(f.read(8), "<i8")[0])
            data[key] = np.frombuffer(f.read(count * np.dtype(kind[key]).itemsize), kind[key])
    out = {}
    for name, (storage, offset, shape, strides) in tensors.items():
        x = data[storage[1]][offset:offset + int(np.prod(shape))].reshape(shape)
        expected = tuple(int(np.prod(shape[i + 1:])) for i in range(len(shape)))
        assert tuple(strides) == expected, f"{name} is not stored row by row"
        out[name] = x
    return out
