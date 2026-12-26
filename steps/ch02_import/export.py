"""Exports a PyTorch model to the .tgraph + .bin format read by the C++ importer.

torch.fx runs forward() once with symbolic values and records every operation.
We walk over that recording and write one text line per operation.
"""
import operator

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn import functional as F


def _one(v):
    """PyTorch allows (3, 3) or 3; we only support square settings."""
    if isinstance(v, (tuple, list)):
        assert len(set(v)) == 1, f"only square settings are supported, got {v}"
        return v[0]
    return v


def export_tgraph(model, name, input_shape, path):
    model = model.eval().cpu()
    traced = fx.symbolic_trace(model)
    ShapeProp(traced).propagate(torch.zeros(input_shape))  # writes the shapes into node.meta
    modules = dict(traced.named_modules())
    lines = ["tgraph 1", f"name {name}"]
    consts, nodes, blob = [], [], bytearray()

    def add_const(const_name, tensor):
        data = tensor.detach().float().contiguous().numpy().astype("<f4").tobytes()
        shape = ",".join(str(d) for d in tensor.shape)
        consts.append(f"const {const_name} {shape} {len(blob)}")
        blob.extend(data)
        return const_name

    def name_of(node):
        return node.name.replace("scaled_dot_product_", "")  # "attention" is long enough

    def add_node(op, node, inputs, attrs=""):
        name = node if isinstance(node, str) else name_of(node)
        nodes.append(f"node {op} {name} {','.join(inputs)} {attrs}".rstrip())

    for node in traced.graph.nodes:
        args = [name_of(a) for a in node.args if isinstance(a, fx.Node)]
        if node.op == "placeholder":
            lines.append(f"input {node.name} {','.join(str(d) for d in input_shape)}")
        elif node.op == "output":
            nodes.append(f"output {args[0]}")
        elif node.op == "call_function" and node.target in (operator.add, torch.add):
            add_node("Add", node, args)
        elif node.op == "call_function" and node.target is F.scaled_dot_product_attention:  # chapter 16
            # One PyTorch function becomes four simple operators. Our MatMul(a, b) computes a * b^T.
            assert node.kwargs == {"is_causal": True}, f"unsupported attention settings: {node.kwargs}"
            q, k, v = args
            depth = node.args[0].meta["tensor_meta"].shape[-1]
            add_node("MatMul", f"{name_of(node)}_scores", [q, k], f"alpha={depth ** -0.5:.9g}")
            add_node("CausalSoftmax", f"{name_of(node)}_weights", [f"{name_of(node)}_scores"])
            add_node("Transpose", f"{name_of(node)}_vt", [v], "perm=0,2,1")
            add_node("MatMul", node, [f"{name_of(node)}_weights", f"{name_of(node)}_vt"])
        elif node.op == "call_module":
            m = modules[node.target]
            t = node.target
            if isinstance(m, nn.Conv2d):
                assert m.groups == 1 and _one(m.dilation) == 1 and m.bias is not None
                w = add_const(f"{t}.weight", m.weight)
                b = add_const(f"{t}.bias", m.bias)
                add_node("Conv2D", node, args + [w, b], f"stride={_one(m.stride)} pad={_one(m.padding)}")
            elif isinstance(m, nn.BatchNorm2d):
                params = [add_const(f"{t}.weight", m.weight), add_const(f"{t}.bias", m.bias),
                          add_const(f"{t}.mean", m.running_mean), add_const(f"{t}.var", m.running_var)]
                add_node("BatchNorm", node, args + params, f"eps={m.eps}")
            elif isinstance(m, nn.Linear):
                params = [add_const(f"{t}.weight", m.weight)]
                if m.bias is not None:
                    params.append(add_const(f"{t}.bias", m.bias))
                # A sequence [1, tokens, features] stays a matrix: the layer is applied to every token.
                is_sequence = len(node.meta["tensor_meta"].shape) == 3
                assert is_sequence or m.bias is not None
                add_node("MatMul" if is_sequence else "Gemm", node, args + params)
            elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
                op = "MaxPool" if isinstance(m, nn.MaxPool2d) else "AvgPool"
                add_node(op, node, args, f"kernel={_one(m.kernel_size)} stride={_one(m.stride)} pad={_one(m.padding)}")
            elif isinstance(m, nn.ReLU):
                add_node("Relu", node, args)
            elif isinstance(m, nn.GELU):  # chapter 18
                add_node("Gelu", node, args, "approximate=1" if m.approximate == "tanh" else "")
            elif isinstance(m, nn.LayerNorm):  # chapter 18
                params = [add_const(f"{t}.weight", m.weight), add_const(f"{t}.bias", m.bias)]
                add_node("LayerNorm", node, args + params, f"eps={m.eps}")
            elif isinstance(m, nn.Flatten):
                add_node("Flatten", node, args)
            elif isinstance(m, nn.Dropout):
                add_node("Identity", node, args)
            elif isinstance(m, nn.Softmax):
                add_node("Softmax", node, args)
            else:
                raise NotImplementedError(f"module {t}: {type(m).__name__}")
        else:
            raise NotImplementedError(f"{node.op} {node.target}")

    with open(path + ".tgraph", "w") as f:
        f.write("\n".join(lines + consts + nodes) + "\n")
    with open(path + ".bin", "wb") as f:
        f.write(blob)
