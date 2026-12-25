"""Tensor compression and quantisation-aware training, after arXiv 2306.01076.

    python -m cgtrain.compress apply core build/runs/core-q4 --linear-bits 4 --embedding-bits 8
    python -m cgtrain.compress export core-q4

A checkpoint's `rl_agent_config.json` may hold a `compress` entry. Every part is
optional and they combine:

    "compress": {
      "quant":     {"linear": 4, "embedding": 8, "activations": true},
      "embedding": {"kind": "ttm", "ranks": [96, 96], "rows": [40, 80, 80], "columns": [8, 8, 12]},
      "linear":    {"kind": "tt", "ranks": {"attention": [24, 128, 32], "feed_forward": [24, 128, 32]}}
    }

`quant` trains the model with the rounding it will have when served. `embedding`
and `linear` replace big matrices by products of small ones: tensor trains as in
the paper, or a plain two-factor `lowrank` product for comparison.

Two things differ from the paper on purpose, so that the trained model is the one
ONNX Runtime runs on a CPU. Weights are rounded in blocks of 32 with one learned
factor per layer on top of each block's own range, which is the layout of the
`MatMulNBits` operator; the paper has a single scale per layer. And the factors
start from an SVD of the trained matrix instead of from scratch.

Prefer `"activations": false`. With 8-bit activations a difference in the last digit
of a float can move a logit by 0.1 to 0.4, enough for the server and the on-device
path to disagree about the same clause. File size and speed are about the same.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .laya_src import BUILD, checkpoint_dir, use_laya

use_laya()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.nn.utils import parametrize  # noqa: E402

BLOCK = 32
EMBEDDING = "encoder.embeddings.tok_embeddings"
# Too small to matter, or a shape the 4-bit kernel has no use for. The loop step also
# turns into constants when a looped model is exported at a fixed loop count.
KEEP_FLOAT = ("act_head", "scorer.3", "encoder.looping")
# Factorised layers: attention and feed-forward, in the encoder and in the head.
ATTENTION, FEED_FORWARD = ("attn.Wqkv", "attn.Wo"), ("mlp.Wi", "mlp.Wo", "linear1", "linear2")


# --- fake quantisation ------------------------------------------------------


def blocks(x, size):
    """`x` with its last dimension cut into blocks, padded with zeros."""
    short = -x.shape[-1] % size
    return F.pad(x, (0, short)).unflatten(-1, (-1, size))


def block_step(x, bits):
    """The step between two levels, per block. Signed, as in ONNX Runtime's own
    quantiser: the largest value lands on the lowest level, which is one further
    from zero than the highest."""
    x = x.detach()
    largest = x.gather(-1, x.abs().argmax(-1, keepdim=True))
    step = largest / -(2 ** (bits - 1))
    return torch.where(step == 0, torch.ones_like(step), step)


def levels(x, step, bits):
    """Integers `x` rounds to. Gradients pass straight through the rounding, and
    not at all where `x` is clipped: equations 1 and 2 of the paper."""
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    scaled = (x / step).clamp(low, high)
    return scaled + (scaled.round() - scaled).detach()


def fake_quantise(x, factor, bits, size=BLOCK):
    """`x` as it will be after storing it in `bits` bits. `factor` is the learned scale."""
    width = x.shape[-1]
    cut = blocks(x.float(), size)
    step = block_step(cut, bits) * factor.float()
    return (levels(cut, step, bits) * step).flatten(-2)[..., :width].to(x.dtype)


def fake_activations(x, size=BLOCK):
    """Inputs as `MatMulNBits` at accuracy level 4 sees them: 8 bits, one scale per
    32 values, worked out for every call."""
    width = x.shape[-1]
    cut = blocks(x.float(), size)
    step = (cut.detach().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    rounded = cut + ((cut / step).round() * step - cut).detach()
    return rounded.flatten(-2)[..., :width].to(x.dtype)


class Rounded(nn.Module):
    """Parametrisation of a weight matrix `[out, in]`."""

    def __init__(self, bits):
        super().__init__()
        self.bits, self.factor = bits, nn.Parameter(torch.ones(()))

    def forward(self, weight):
        return fake_quantise(weight, self.factor, self.bits)


def embedding_block(bits, width):
    """8-bit tables keep one scale per row, which costs little and needs only
    standard ONNX operators. 4 bits need smaller blocks."""
    return width if bits == 8 else BLOCK


def round_output(module, _inputs, output):
    # Rounding the rows that were read equals rounding the table, without touching
    # the other rows.
    return fake_quantise(output, module.quant_factor, module.quant_bits,
                         embedding_block(module.quant_bits, output.shape[-1]))


def round_input(_module, inputs):
    if len(inputs) == 3:  # attention: query, key and value are one tensor
        seen = {id(x): fake_activations(x) for x in inputs}
        return tuple(seen[id(x)] for x in inputs)
    return (fake_activations(inputs[0]), *inputs[1:])


def quantise(model, linear=None, embedding=None, activations=True):
    """Switch on rounding. `linear` and `embedding` are 4, 8 or None."""
    for bits in (linear, embedding):
        if bits not in (None, 4, 8):
            raise ValueError(f"{bits}-bit weights are not supported, only 4 and 8")
    for name, module in list(model.named_modules()):
        if name.startswith(KEEP_FLOAT):
            continue
        attention = isinstance(module, nn.MultiheadAttention)
        if linear and (attention or isinstance(module, nn.Linear)):
            parametrize.register_parametrization(module, "in_proj_weight" if attention else "weight",
                                                 Rounded(linear), unsafe=True)
            # nn.MultiheadAttention reads the weight of `out_proj` without calling it, so
            # its input cannot be rounded here. `bake` has it served the same way.
            if activations and not name.endswith("self_attn.out_proj"):
                module.register_forward_pre_hook(round_input)
        elif embedding and isinstance(module, nn.Embedding) and name.startswith(EMBEDDING):
            module.quant_bits = embedding
            module.quant_factor = nn.Parameter(torch.ones(()))
            module.register_forward_hook(round_output)
    return model


def scale_parameters(model):
    """The learned scales, for an optimiser group of their own without weight decay."""
    return [p for name, p in model.named_parameters()
            if name.endswith(".quant_factor") or (".parametrizations." in name and name.endswith(".factor"))]


# --- tensor trains ----------------------------------------------------------


def split_size(size):
    """`size` as two factors, the larger first, as close as they get."""
    small = next(n for n in range(math.isqrt(size), 0, -1) if size % n == 0)
    return size // small, small


def svd(matrix, rank):
    """Best rank-`rank` product `left @ right`, the singular values shared evenly."""
    u, s, v = torch.linalg.svd(matrix, full_matrices=False)
    root = s[:rank].sqrt()
    return u[:, :rank] * root, root[:, None] * v[:rank]


class TTLinear(nn.Module):
    """`y = W x + b` with W as four tensor-train cores.

    Rows and columns are both split in two, W[(i_a, i_b), (j_a, j_b)], and the input
    is folded into the train from the right. The order of the row factors is chosen so
    that no transpose is needed between the four products.
    """

    def __init__(self, inputs, outputs, ranks, bias):
        super().__init__()
        (self.in_a, in_b), (self.out_a, out_b) = split_size(inputs), split_size(outputs)
        r1, r2, r3 = ranks
        self.shape = (outputs, inputs)
        self.first = nn.Linear(in_b, r3, bias=False)
        self.second = nn.Linear(self.in_a * r3, r2, bias=False)
        self.third = nn.Linear(r2, self.out_a * r1, bias=False)
        self.fourth = nn.Linear(r1, out_b, bias=False)
        self.bias = nn.Parameter(torch.zeros(outputs)) if bias else None

    def forward(self, x):
        x = self.first(x.unflatten(-1, (self.in_a, -1))).flatten(-2)
        x = self.fourth(self.third(self.second(x)).unflatten(-1, (self.out_a, -1))).flatten(-2)
        return x if self.bias is None else x + self.bias

    @torch.no_grad()
    def fit(self, weight):
        r1, r2, r3 = self.fourth.in_features, self.second.out_features, self.first.out_features
        left, right = svd(weight.float(), r2)                          # [out, r2] [r2, in]
        rows = left.unflatten(0, (self.out_a, -1)).permute(0, 2, 1)    # [out_a, r2, out_b]
        a, b = svd(rows.flatten(0, 1), r1)
        self.third.weight.copy_(a.unflatten(0, (self.out_a, r2)).permute(0, 2, 1).flatten(0, 1))
        self.fourth.weight.copy_(b.T)
        a, b = svd(right.unflatten(1, (self.in_a, -1)).flatten(0, 1), r3)
        self.second.weight.copy_(a.unflatten(0, (r2, self.in_a)).flatten(1))
        self.first.weight.copy_(b)

    @torch.no_grad()
    def matrix(self):
        bias, self.bias = self.bias, None
        out = self(torch.eye(self.shape[1])).T
        self.bias = bias
        return out


class LowRankLinear(nn.Module):
    """`y = L (R x) + b`: the two-factor product, for comparison at equal size."""

    def __init__(self, inputs, outputs, ranks, bias):
        super().__init__()
        self.shape = (outputs, inputs)
        self.first = nn.Linear(inputs, ranks[0], bias=False)
        self.second = nn.Linear(ranks[0], outputs, bias=False)
        self.bias = nn.Parameter(torch.zeros(outputs)) if bias else None

    def forward(self, x):
        x = self.second(self.first(x))
        return x if self.bias is None else x + self.bias

    @torch.no_grad()
    def fit(self, weight):
        left, right = svd(weight.float(), self.first.out_features)
        self.second.weight.copy_(left)
        self.first.weight.copy_(right)

    @torch.no_grad()
    def matrix(self):
        return self.second.weight @ self.first.weight


def row_factors(rows):
    """Three factors near the cube root, in rising order, with the least padding."""
    edge = round(rows ** (1 / 3))
    found = []
    for a in range(max(1, edge // 2), edge + 2):
        for b in range(a, 2 * edge + 1):
            c = max(b, math.ceil(rows / (a * b)))
            if c <= 2 * edge:
                found.append((a * b * c, a + b + c, [a, b, c]))
    return min(found)[2]


def column_factors(width):
    """Three factors of `width`, as close to each other as they get."""
    found = [(a, b, width // (a * b)) for a in range(1, math.isqrt(width) + 1) if width % a == 0
             for b in range(a, width // a + 1) if width // a % b == 0 and width // (a * b) >= b]
    return list(min(found, key=sum))


class TTMEmbedding(nn.Module):
    """A token table as three tensor-train-matrix cores.

    Each core is a small table holding one slice per row index, so a lookup reads
    three rows and multiplies them. The full table never exists.
    """

    def __init__(self, rows, columns, ranks):
        super().__init__()
        (m1, m2, m3), (n1, n2, n3) = rows, columns
        # A higher rank than a core's own size adds nothing.
        p1, p2 = min(ranks[0], m1 * n1), min(ranks[1], m3 * n3)
        self.rows, self.columns, self.ranks = tuple(rows), tuple(columns), (p1, p2)
        self.first = nn.Embedding(m1, n1 * p1)
        self.second = nn.Embedding(m2, p1 * n2 * p2)
        self.third = nn.Embedding(m3, p2 * n3)

    def forward(self, ids):
        (_, m2, m3), (n1, _, _), (p1, p2) = self.rows, self.columns, self.ranks
        a = self.first(ids // (m2 * m3)).unflatten(-1, (n1, p1))
        b = self.second(ids // m3 % m2).unflatten(-1, (p1, -1))
        c = self.third(ids % m3).unflatten(-1, (p2, -1))
        return ((a @ b).flatten(-2).unflatten(-1, (-1, p2)) @ c).flatten(-2)

    @torch.no_grad()
    def fit(self, table):
        (m1, m2, m3), (n1, n2, n3), (p1, p2) = self.rows, self.columns, self.ranks
        table = F.pad(table.float(), (0, 0, 0, m1 * m2 * m3 - len(table)))
        x = table.view(m1, m2, m3, n1, n2, n3).permute(0, 3, 1, 4, 2, 5).reshape(m1 * n1, -1)
        u = torch.linalg.eigh(x @ x.T)[1].flip(1)[:, :p1]
        x = (u.T @ x).reshape(-1, m3 * n3)
        v = torch.linalg.eigh(x.T @ x)[1].flip(1)[:, :p2]
        self.first.weight.copy_(u.reshape(m1, n1 * p1))
        middle = (x @ v).reshape(p1, m2, n2, p2)
        self.second.weight.copy_(middle.permute(1, 0, 2, 3).flatten(1))
        self.third.weight.copy_(v.reshape(m3, n3, p2).permute(0, 2, 1).flatten(1))
        self.balance()

    @torch.no_grad()
    def balance(self):
        """Give the cores the same typical size, so one learning rate suits all three."""
        cores = (self.first.weight, self.second.weight, self.third.weight)
        sizes = [core.pow(2).mean().sqrt().clamp_min(1e-12) for core in cores]
        target = (sizes[0] * sizes[1] * sizes[2]) ** (1 / 3)
        for core, size in zip(cores, sizes):
            core.mul_(target / size)


class LowRankEmbedding(nn.Module):
    """Narrow rows and one projection, for comparison at equal size."""

    def __init__(self, rows, width, rank):
        super().__init__()
        self.table, self.project = nn.Embedding(rows, rank), nn.Linear(rank, width, bias=False)

    def forward(self, ids):
        return self.project(self.table(ids))

    @torch.no_grad()
    def fit(self, table):
        table, rank = table.float(), self.table.embedding_dim
        v = torch.linalg.eigh(table.T @ table)[1].flip(1)[:, :rank]
        self.table.weight.copy_(table @ v)
        self.project.weight.copy_(v)


def error(module, table, chunk=8192):
    """Share of the matrix's squared size that the factors miss."""
    with torch.no_grad():
        if hasattr(module, "matrix"):
            return float((module.matrix() - table).pow(2).sum() / table.pow(2).sum())
        missed = sum(float((module(torch.arange(i, min(i + chunk, len(table)))) - table[i:i + chunk]).pow(2).sum())
                     for i in range(0, len(table), chunk))
    return missed / float(table.pow(2).sum())


def ranks_for(kind, inputs, outputs, share):
    """The ranks that keep about `share` of a matrix's parameters.

    Tensor trains get one rank throughout, as in the paper. The outer cores cannot
    have a rank above their own dimension (24 to 48 here), so from about 10% of the
    parameters on, a train is a plain low-rank product with two small extra factors.
    """
    budget = share * inputs * outputs
    if kind == "lowrank":
        return [max(1, round(budget / (inputs + outputs)))]
    (in_a, in_b), (out_a, out_b) = split_size(inputs), split_size(outputs)

    def ranks(r):
        return min(r, out_b), r, min(r, in_b)

    def size(r):
        r1, r2, r3 = ranks(r)
        return in_b * r3 + in_a * r3 * r2 + r2 * out_a * r1 + r1 * out_b

    return list(ranks(min(range(1, min(inputs, outputs) + 1), key=lambda r: abs(size(r) - budget))))


def replace(model, name, new):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, new)


def factorise(model, spec, fit):
    """Swap in the factorised modules. With `fit`, start them from the weights they
    replace and return the error of each; otherwise a checkpoint fills them."""
    errors = {}
    table = spec.get("embedding")
    if table:
        old = model.get_submodule(EMBEDDING)
        if table["kind"] == "ttm":
            new = TTMEmbedding(table["rows"], table["columns"], table["ranks"])
        else:
            new = LowRankEmbedding(old.num_embeddings, old.embedding_dim, table["ranks"][0])
        if fit:
            new.fit(old.weight)
            errors[EMBEDDING] = error(new, old.weight)
        replace(model, EMBEDDING, new)
    linear = spec.get("linear")
    if linear:
        kind = TTLinear if linear["kind"] == "tt" else LowRankLinear
        for name, module in list(model.named_modules()):
            group = ("attention" if name.endswith(ATTENTION) else "feed_forward" if name.endswith(FEED_FORWARD) else None)
            if not isinstance(module, nn.Linear) or group is None:
                continue
            ranks = linear.get("ranks", {}).get(group) or (
                ranks_for(linear["kind"], module.in_features, module.out_features, linear["share"]))
            new = kind(module.in_features, module.out_features, ranks, module.bias is not None)
            if fit:
                new.fit(module.weight)
                errors[name] = error(new, module.weight)
                if module.bias is not None:
                    new.bias.data.copy_(module.bias)
            replace(model, name, new)
            parent = model.get_submodule(name.rpartition(".")[0])
            if isinstance(parent, nn.TransformerEncoderLayer):
                # Its shortcut for inference reads `linear1.weight`, which is gone.
                parent.activation_relu_or_gelu = 0
    return errors


def prepare(model, cfg):
    """Give a freshly built model the structure `cfg` asks for. Call it before
    `load_state_dict`. Without a `compress` entry it changes nothing."""
    spec = cfg.get("compress") or {}
    factorise(model, spec, fit=False)
    if spec.get("quant"):
        quantise(model, **spec["quant"])
    return model


def compress(model, cfg, spec):
    """`(model, cfg, errors)`: a trained model turned into a compressed one, ready to
    train further. `spec` is a `compress` entry."""
    if cfg.get("compress"):
        raise ValueError("the checkpoint is compressed already")
    table = spec.get("embedding")
    if table and table["kind"] == "ttm":
        rows, width = model.get_submodule(EMBEDDING).weight.shape
        spec = {**spec, "embedding": {"rows": row_factors(rows), "columns": column_factors(width), **table}}
    model.float()
    errors = factorise(model, spec, fit=True)
    if spec.get("quant"):
        quantise(model, **spec["quant"])
    return model, dict(cfg, compress=spec), errors


# --- checkpoints ------------------------------------------------------------


def load(path):
    """`(model, tokenizer, config)` for any checkpoint, compressed or not, on the CPU."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from . import looped

    path = checkpoint_dir(path)
    cfg = json.loads((path / "rl_agent_config.json").read_text(encoding="utf-8"))
    model = looped.build_model({k: v for k, v in cfg.items() if k != "compress"}, encoder_dir=str(path / "encoder"))
    prepare(model, cfg)
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return model.float().eval(), AutoTokenizer.from_pretrained(path / "tokenizer"), cfg


def save(model, tok, cfg, path):
    from laya.train import save_checkpoint

    save_checkpoint(model, tok, cfg, str(path))


# --- export -----------------------------------------------------------------


@torch.no_grad()
def pack(weight, factor, bits, size):
    """`(levels, steps)` exactly as training rounds them."""
    cut = blocks(weight.float(), size)
    step = block_step(cut, bits) * factor.float()
    return levels(cut, step, bits).to(torch.int8), step[..., 0]


@torch.no_grad()
def bake(model):
    """Replace every rounded weight by its rounded value and drop the training
    machinery. Returns what the ONNX file needs to store them as integers."""
    packed = []
    for name, module in list(model.named_modules()):
        if parametrize.is_parametrized(module):
            tensor = next(iter(module.parametrizations))
            entry = module.parametrizations[tensor]
            rounded = entry[0]
            q, step = pack(entry.original, rounded.factor, rounded.bits, BLOCK)
            packed.append({"kind": "linear", "bits": rounded.bits, "levels": q.numpy(), "steps": step.numpy(),
                           "width": entry.original.shape[1],
                           "activations": round_input in module._forward_pre_hooks.values()})
            parametrize.remove_parametrizations(module, tensor, leave_parametrized=True)
        if hasattr(module, "quant_bits"):
            size = embedding_block(module.quant_bits, module.embedding_dim)
            q, step = pack(module.weight, module.quant_factor, module.quant_bits, size)
            packed.append({"kind": "embedding", "bits": module.quant_bits, "levels": q.numpy(),
                           "steps": step.numpy(), "width": module.embedding_dim})
            module.weight.copy_((q * step[..., None]).flatten(-2)[:, :module.embedding_dim])
            del module.quant_bits, module.quant_factor
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
    return packed


def dense(entry, rows=slice(None)):
    values = entry["levels"][rows].astype(np.float32) * entry["steps"][rows][..., None]
    return values.reshape(len(values), -1)[:, :entry["width"]]


def fingerprint(matrix):
    return matrix.shape, np.ascontiguousarray(matrix, dtype=np.float32).tobytes()[:4096]


def store_linear(graph, node, entry, rows):
    """`MatMul` with a constant becomes ONNX Runtime's `MatMulNBits`."""
    from onnx import helper, numpy_helper

    q, step = entry["levels"][rows], entry["steps"][rows].astype(np.float32)
    data = (q.astype(np.int16) + 2 ** (entry["bits"] - 1)).astype(np.uint8)
    if entry["bits"] == 4:
        data = data[..., 0::2] | (data[..., 1::2] << 4)
    name = node.output[0] + "_packed"
    graph.initializer.extend([numpy_helper.from_array(np.ascontiguousarray(data), name),
                              numpy_helper.from_array(np.ascontiguousarray(step), name + "_scale")])
    at = list(graph.node).index(node)
    graph.node.remove(node)
    graph.node.insert(at, helper.make_node(
        "MatMulNBits", [node.input[0], name, name + "_scale"], [node.output[0]], node.name or name,
        domain="com.microsoft", K=entry["width"], N=len(q), bits=entry["bits"], block_size=BLOCK,
        accuracy_level=4 if entry["activations"] else 1))


def store_embedding(graph, node, entry):
    from onnx import TensorProto, helper, numpy_helper

    (table, ids), out, at = node.input, node.output[0], list(graph.node).index(node)
    rows = entry["levels"].reshape(len(entry["levels"]), -1)[:, :entry["width"]]
    step = entry["steps"].astype(np.float32)
    graph.node.remove(node)
    if entry["bits"] == 4:
        nibbles = rows.reshape(-1).astype(np.uint8) & 15
        data = TensorProto(name=table + "_int4", data_type=TensorProto.INT4, dims=rows.shape,
                           raw_data=(nibbles[0::2] | (nibbles[1::2] << 4)).tobytes())
        graph.initializer.extend([data, numpy_helper.from_array(step, table + "_scale")])
        graph.node.insert(at, helper.make_node(
            "GatherBlockQuantized", [data.name, ids, table + "_scale"], [out], out + "_node",
            domain="com.microsoft", bits=4, block_size=BLOCK, gather_axis=0, quantize_axis=1))
        return
    graph.initializer.extend([numpy_helper.from_array(np.ascontiguousarray(rows), table + "_int8"),
                              numpy_helper.from_array(step, table + "_scale")])
    for new in reversed([
        helper.make_node("Gather", [table + "_int8", ids], [out + "_int8"], out + "_read", axis=0),
        helper.make_node("Cast", [out + "_int8"], [out + "_cast"], out + "_float", to=TensorProto.FLOAT),
        helper.make_node("Gather", [table + "_scale", ids], [out + "_scale"], out + "_read_scale", axis=0),
        helper.make_node("Mul", [out + "_cast", out + "_scale"], [out], out + "_restore"),
    ]):
        graph.node.insert(at, new)


def store_packed(path, packed):
    """Rewrite an exported graph so the rounded weights are stored as integers.

    Weights are found by value, because the exporter renames and transposes them.
    Returns how many weights it stored; every one must be found.
    """
    import onnx
    from onnx import helper, numpy_helper

    from .shrink import drop_unused, fold_constants

    model = onnx.load(str(path))
    graph = model.graph
    fold_constants(model)
    known = {}
    for number, entry in enumerate(packed):
        parts = [slice(None)]
        if entry["kind"] == "linear" and len(entry["levels"]) == 3 * entry["width"]:
            third = entry["width"]  # query, key and value projections the exporter may split
            parts += [slice(i * third, (i + 1) * third) for i in range(3)]
        for rows in parts:
            known[entry["kind"], *fingerprint(dense(entry, rows))] = (number, entry, rows)
    constants = {i.name: i for i in graph.initializer}
    found = set()
    for node in list(graph.node):
        kind, at = {"MatMul": ("linear", 1), "Gather": ("embedding", 0)}.get(node.op_type, (None, 0))
        if kind is None or node.input[at] not in constants or len(constants[node.input[at]].dims) != 2:
            continue
        value = numpy_helper.to_array(constants[node.input[at]])
        hit = known.get((kind, *fingerprint(value.T if kind == "linear" else value)))
        if hit is None:
            continue
        number, entry, rows = hit
        if kind == "linear":
            store_linear(graph, node, entry, rows)
        else:
            store_embedding(graph, node, entry)
        found.add(number)
    if len(found) != len(packed):
        raise RuntimeError(f"found {len(found)} of {len(packed)} rounded weights in the exported graph")
    drop_unused(graph)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    del graph.value_info[:]
    for old in Path(path).parent.glob("model.onnx*"):
        old.unlink()
    # ClauseGuard refuses a checkpoint without `model.onnx.data`, however small it is.
    onnx.save(model, str(path), save_as_external_data=True, location="model.onnx.data", size_threshold=1024)
    return len(found)


def compare(checkpoint, onnx_dir, rows):
    """The trained model, rounding included, against the served one on real prompts."""
    from .predict import build_items, onnx_forward, run_items, torch_forward

    model, tok, cfg = load(checkpoint)
    items = build_items(tok, rows, cfg)
    ours = run_items(torch_forward(model, torch.device("cpu")), tok, items, cfg, batch_size=4)
    served = run_items(onnx_forward(onnx_dir), tok, items, cfg, batch_size=4)
    gaps = [float(np.abs(a[0] - b[0]).max()) for a, b in zip(ours, served)]
    return {"questions": len(items), "max_logit_difference": round(max(gaps), 4),
            "median_logit_difference": round(float(np.median(gaps)), 4),
            "same_answer": sum(int(a[0].argmax() == b[0].argmax()) for a, b in zip(ours, served))}


def export(checkpoint, out_root=BUILD / "onnx", name=None, verify=True):
    """Export any checkpoint through Laya's pinned exporter, then store rounded
    weights as integers. Returns the folder ClauseGuard loads. `verify` runs the
    exporter's own check, which happens before the weights become integers."""
    from safetensors.torch import save_file

    from . import looped
    from .export import exporter

    source = checkpoint_dir(checkpoint)
    model, _, cfg = load(source)
    packed = bake(model)
    name = name or source.name
    staged = BUILD / "export-source" / name
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    # Full precision: the rounded values have to survive exactly.
    save_file({k: v.detach().clone().contiguous() for k, v in model.state_dict().items()},
              str(staged / "model.safetensors"))
    for folder in ("encoder", "tokenizer"):
        shutil.copytree(source / folder, staged / folder)
    shape = {k: v for k, v in cfg.get("compress", {}).items() if k != "quant"}
    (staged / "rl_agent_config.json").write_text(json.dumps(dict(cfg, compress=shape), indent=2), encoding="utf-8")

    tool = exporter()
    tool.build_model = lambda c, encoder_dir=None, **kw: prepare(
        looped.build_model({k: v for k, v in c.items() if k != "compress"}, encoder_dir=encoder_dir, **kw), c)
    out = Path(tool.export_one(str(staged), out_root=str(out_root), token=None, opset=18, do_verify=verify, force=True))
    shutil.rmtree(staged)
    if packed:
        store_packed(out / "model.onnx", packed)
    (out / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out


# --- distillation, layer by layer -------------------------------------------


class HiddenStates:
    """Records the embedding output and every encoder layer's output, in the order
    they run. A looped layer appears once per loop."""

    def __init__(self, model):
        self.states, self.open = [], False
        model.encoder.embeddings.register_forward_hook(self._start)
        for layer in model.encoder.layers:
            layer.register_forward_hook(self._add)

    def _start(self, _module, _inputs, output):
        self.states, self.open = [output], True

    def _add(self, _module, _inputs, output):
        if self.open:
            self.states.append(output[0] if isinstance(output, tuple) else output)

    def take(self):
        """The states of the last run. Gradient checkpointing runs layers again during
        the backward pass; those runs are not recorded."""
        states, self.states, self.open = self.states, [], False
        return states


def match_states(teacher_layers, sources=None, loop=None, loops=None):
    """For each student state, the index of the teacher state it should equal, or None.

    `sources[i]` is the teacher layer that student layer i was copied from. A student
    state feeds the next student layer, so it is matched with what that layer's
    original received. `loop` is the config entry of a looped model: there only the
    end of each pass is matched, spread evenly over the teacher layers the block stands
    in for.
    """
    sources = list(sources if sources is not None else range(teacher_layers))
    if loop:
        sources = list(loop["source_layers"])
    after = [*sources[1:], teacher_layers]
    loops = (loops or loop["loops"]) if loop else 1
    if loops == 1:
        return [sources[0], *after]
    start, stop = loop["start"], loop["start"] + loop["length"]
    first, end = sources[start], after[stop - 1]
    out = [sources[0], *after[:start]]
    for k in range(1, loops + 1):
        out += [None] * (loop["length"] - 1) + [first + round(k * (end - first) / loops)]
    return out + after[stop:]


def state_loss(student, teacher, attention_mask, relative=True):
    """MSE plus cosine distance over real tokens. `relative` divides the MSE by the
    teacher's own size: ModernBERT's states grow from layer to layer, and the raw MSE
    of the paper would let the last layers drown the rest."""
    keep = attention_mask.bool()
    student, teacher = student.float()[keep], teacher.detach().float()[keep]
    mse = (student - teacher).pow(2).mean()
    if relative:
        mse = mse / teacher.pow(2).mean().clamp_min(1e-6)
    return mse + (1 - F.cosine_similarity(student, teacher, dim=-1)).mean()


def attention_loss(student, teacher, attention_mask):
    """Cross-entropy between attention maps `[batch, heads, query, key]`."""
    each = -(teacher.detach().float() * student.float().clamp_min(1e-9).log()).sum(-1)
    keep = attention_mask.bool()[:, None].expand_as(each)
    return each[keep].mean()


def soft_label_loss(student, teacher, marker_mask, temperature=1.0):
    """Cross-entropy with the teacher's softened answers, over each row's options."""
    student, teacher = ((x.float() / temperature).masked_fill(~marker_mask, -1e4) for x in (student, teacher.detach()))
    return -(teacher.softmax(-1) * student.log_softmax(-1) * marker_mask).sum(-1).mean()


def stages(match):
    """The paper's order: the embedding first, then one more matched state at a time,
    and finally everything with the soft labels (`"all"`)."""
    return [i for i, target in enumerate(match) if target is not None] + ["all"]


def stage_loss(stage, student, teacher, match, attention_mask, logits=None, attentions=None,
               relative=True, temperature=1.0):
    """The paper's L_i, or L_all for the stage `"all"`.

    `student` and `teacher` are lists from `HiddenStates.take()`. `logits` is
    `(student, teacher, marker_mask)`, needed for `"all"`. `attentions` is a list of
    `(student, teacher)` maps or None: the fast attention path does not return maps,
    and without them that term is left out.
    """
    last = len(match) - 1 if stage == "all" else stage
    loss = sum(state_loss(student[i], teacher[target], attention_mask, relative)
               for i, target in enumerate(match[:last + 1]) if target is not None)
    if attentions is not None:
        loss = loss + sum(attention_loss(s, t, attention_mask) for s, t in attentions[:last])
    if stage == "all":
        loss = loss + soft_label_loss(*logits, temperature=temperature)
    return loss


# --- command line -----------------------------------------------------------


def spec_from(args):
    spec = {}
    if args.linear_bits or args.embedding_bits:
        spec["quant"] = {"linear": args.linear_bits, "embedding": args.embedding_bits,
                         "activations": not args.float_activations}
    if args.embedding:
        spec["embedding"] = {"kind": args.embedding, "ranks": args.embedding_ranks}
    if args.linear:
        spec["linear"] = {"kind": args.linear, "share": args.linear_share}
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("apply", help="compress a trained checkpoint; train it further afterwards")
    p.add_argument("checkpoint", help="`base`, a run name or a checkpoint folder")
    p.add_argument("out")
    p.add_argument("--linear-bits", type=int, choices=(4, 8))
    p.add_argument("--embedding-bits", type=int, choices=(4, 8))
    p.add_argument("--float-activations", action="store_true", help="do not round layer inputs to 8 bits")
    p.add_argument("--embedding", choices=("ttm", "lowrank"))
    p.add_argument("--embedding-ranks", type=int, nargs="+", default=[96, 96])
    p.add_argument("--linear", choices=("tt", "lowrank"))
    p.add_argument("--linear-share", type=float, default=0.5, help="share of each matrix's parameters to keep")
    p = commands.add_parser("export", help="write the ONNX folder ClauseGuard loads")
    p.add_argument("checkpoint")
    p.add_argument("--out", default=str(BUILD / "onnx"))
    p.add_argument("--limit", type=int, default=16, help="validation rows for the comparison with the trained model")
    args = parser.parse_args()
    if args.command == "export":
        from .predict import read_rows

        out = export(args.checkpoint, args.out)
        rows = read_rows(BUILD / "data" / "eval" / "val.jsonl")
        result = compare(args.checkpoint, out, rows[::max(1, len(rows) // args.limit)][:args.limit])
        result["bytes"] = sum(f.stat().st_size for f in out.glob("model.onnx*"))
        (out / "export.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"model_dir": str(out), **result}, indent=2))
        return
    model, tok, cfg = load(args.checkpoint)
    model, cfg, errors = compress(model, cfg, spec_from(args))
    save(model, tok, cfg, args.out)
    print(json.dumps({"out": args.out, "parameters": sum(p.numel() for p in model.parameters()),
                      "missed_share_of_weight": {k: round(v, 4) for k, v in errors.items()}}, indent=2))


if __name__ == "__main__":
    main()
