"""Looped Laya: a small Laya that can run its middle block more than once.

    python -m cgtrain.looped --teacher core --arm core --layout 3/6/1
    python -m cgtrain.looped --teacher core --arm core --layout 3/6/1 --loops 1

The layout names how many input, block and output layers the model keeps. They are
copied from a fine-tuned standard Laya, which then teaches the smaller model. The
block may run up to `--loops` times, after "Elastic Latent Recurrence" (arXiv
2610.12582). With h the block's input, loop 1 is the plain block:

    s_1 = R(h)
    z_i = (1 + scale(c_i)) * renorm(s_{i-1} + h) + shift(c_i) + inject(c_i) * h
    s_i = s_{i-1} + exit(c_i) * beta_i * (R(z_i) - s_{i-1})          for i >= 2

`c_i` encodes i/k and k/K, and `beta_i` is a learned gate. The exit head
starts at `--loop-start` and the other heads at zero. With an exit of zero the extra
loops hardly learnt to do anything, so every loop count gave the one-loop answer.

One checkpoint serves every loop count: one loop is the fast setting, more loops
cost more time and no more memory for weights. The `loop` entry in
`rl_agent_config.json` says which layers form the block and how often it runs. A
checkpoint without that entry is an ordinary Laya checkpoint; `load_any` reads both.

`--loops 1` trains the same small model without looping and saves an ordinary
checkpoint. It is the control that shows whether looping helps. `--layout 6/9/7`
keeps all 22 layers; that model has nothing to learn from its teacher, so it trains
on the labels alone.

A last short stage can train a finished model with the rounding it is served with:

    python -m cgtrain.looped --teacher TEACHER --arm core --start RUN --linear-bits 8 --embedding-bits 8 --epochs 1

Teacher and student read the same tokens, so for a small vocabulary trim the
teacher first (`cgtrain.shrink vocab`) and use the trimmed one from the start.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

from .laya_src import BUILD, checkpoint_dir, use_laya
from .predict import INPUTS, build_items, encode, read_rows, records, run_items, softmax, torch_forward

use_laya()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from laya import common  # noqa: E402
from laya.train import load_checkpoint, resolve_device, save_checkpoint, soft_ce_loss  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from transformers.masking_utils import (  # noqa: E402
    create_bidirectional_mask,
    create_bidirectional_sliding_window_mask,
)
from transformers.modeling_outputs import BaseModelOutput  # noqa: E402
from transformers.models.modernbert.modeling_modernbert import ModernBertModel  # noqa: E402

DEPTH_FEATURES = 64
MASKED = -1e4


def sinusoid(value, size=DEPTH_FEATURES):
    """Sinusoidal features of `value`, a `[rows]` tensor in [0, 1]."""
    half = size // 2
    rates = torch.exp(-math.log(1000.0) * torch.arange(half, device=value.device, dtype=torch.float32) / half)
    angles = 1000.0 * value[:, None].float() * rates[None]
    return torch.cat([angles.sin(), angles.cos()], -1)


class LayerLoopMod(nn.Module):
    """ELR Eq. 4 per-layer loop conditioning: AdaLN scale/shift, a loop-gated
    low-rank adapter, and an output residual scale. Zero-initialised so every
    layer starts as the exact identity modification of the pretrained layer."""

    def __init__(self, hidden_size, cond_dim=64, rank=32):
        super().__init__()
        self.to_mod = nn.Linear(cond_dim, 3 * hidden_size)
        self.adapter_down = nn.Linear(hidden_size, rank, bias=False)
        self.adapter_up = nn.Linear(rank, hidden_size, bias=False)
        self.adapter_gate = nn.Linear(cond_dim, rank)
        for zero in (self.to_mod.weight, self.to_mod.bias, self.adapter_gate.weight, self.adapter_gate.bias):
            nn.init.zeros_(zero)

    def forward(self, state, cond, run_layer):
        gamma, beta, alpha = self.to_mod(cond).to(state.dtype).chunk(3, -1)
        gate = self.adapter_gate(cond).to(state.dtype)
        inv_rms = state.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        normed = (state.float() * inv_rms).to(state.dtype)
        modulated = state + (gamma * normed + beta) + self.adapter_up(gate * self.adapter_down(normed))
        return state + (1.0 + alpha) * (run_layer(modulated) - modulated)


class LoopStep(nn.Module):
    """Everything looping adds to a standard checkpoint: the learned gate and the
    loop conditioning. When `per_layer` is set (ELR Eq. 4), each recurrent and
    output layer also gets its own loop-conditioned AdaLN + low-rank adapter."""

    CONDITION, GATE_RANK = 32, 16

    def __init__(self, hidden_size, block_layers=0, output_layers=0, per_layer=None):
        super().__init__()
        cond_dim = per_layer["cond_dim"] if per_layer else self.CONDITION
        self.condition = nn.Sequential(nn.Linear(2 * DEPTH_FEATURES, cond_dim), nn.SiLU())
        self.heads = nn.Linear(cond_dim, 4 * hidden_size)
        self.gate_down = nn.Linear(hidden_size, self.GATE_RANK, bias=False)
        self.gate_up = nn.Linear(self.GATE_RANK, hidden_size)
        self.rate = nn.Parameter(torch.zeros(hidden_size))
        for zero in (self.heads.weight, self.heads.bias, self.gate_up.weight, self.gate_up.bias):
            nn.init.zeros_(zero)
        if per_layer:
            rank = per_layer["rank"]
            self.block_mods = nn.ModuleList(
                [LayerLoopMod(hidden_size, cond_dim, rank) for _ in range(block_layers)]
            )
            self.output_mods = nn.ModuleList(
                [LayerLoopMod(hidden_size, cond_dim, rank) for _ in range(output_layers)]
            )

    def start(self, strength):
        """Sets how far an extra loop moves the state before any training. From zero,
        the exit weight has to grow before the loop does anything at all."""
        with torch.no_grad():
            self.heads.bias.chunk(4)[3].fill_(strength)

    def embed(self, loop, loops, max_loops, device):
        point = torch.tensor([loop / loops, loops / max_loops], device=device)
        return self.condition(sinusoid(point).reshape(1, 1, -1).to(self.heads.weight.dtype))

    def step(self, state, block_input, block, condition):
        scale, shift, inject, leave = self.heads(condition).to(state.dtype).chunk(4, -1)
        mixed = state + block_input

        def size(x):
            return x.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()

        unit = (mixed.float() / size(mixed)).to(state.dtype)
        # The pretrained block expects inputs as large as the ones it was trained on.
        entry = (1 + scale) * unit * size(block_input).to(state.dtype) + shift + inject * block_input
        gate = torch.sigmoid(self.gate_up(self.gate_down(unit))) * nn.functional.softplus(self.rate)
        return state + leave * gate.to(state.dtype) * (block(entry) - state)

    def forward(self, state, block_input, block, loop, loops, max_loops):
        condition = self.embed(loop, loops, max_loops, state.device)
        return self.step(state, block_input, block, condition)


class LoopedModernBert(ModernBertModel):
    """ModernBERT that runs layers `[start, start + length)` `loops` times."""

    @classmethod
    def build(cls, config, loop):
        with common._no_init_weights():
            encoder = cls._from_config(config, attn_implementation="sdpa")
        encoder.loop = dict(loop)
        output_layers = config.num_hidden_layers - (loop["start"] + loop["length"])
        encoder.looping = LoopStep(
            config.hidden_size,
            block_layers=loop["length"],
            output_layers=output_layers,
            per_layer=loop.get("per_layer"),
        )
        return encoder

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **_):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = self.embeddings(input_ids=input_ids)
        inputs = {"config": self.config, "inputs_embeds": hidden, "attention_mask": attention_mask}
        masks = {"full_attention": create_bidirectional_mask(**inputs),
                 "sliding_attention": create_bidirectional_sliding_window_mask(**inputs)}
        rotary = {kind: self.rotary_emb(hidden, position_ids, kind) for kind in set(self.config.layer_types)}

        def run(state, layers, mods=None, cond=None):
            for idx, layer in enumerate(layers):
                kind = layer.attention_type
                call = lambda x, _l=layer, _k=kind: _l(x, attention_mask=masks[_k], position_embeddings=rotary[_k])
                state = mods[idx](state, cond, call) if mods is not None else call(state)
            return state

        start, stop = self.loop["start"], self.loop["start"] + self.loop["length"]
        loops, max_loops = self.loop["loops"], self.loop["max_loops"]
        per_layer = bool(self.loop.get("per_layer")) and self.looping is not None
        block = self.layers[start:stop]
        block_input = run(hidden, self.layers[:start])
        if per_layer:
            cond1 = self.looping.embed(1, loops, max_loops, hidden.device)
            state = run(block_input, block, self.looping.block_mods, cond1)
            loop_states = [state]
            for i in range(2, loops + 1):
                cond_i = self.looping.embed(i, loops, max_loops, hidden.device)
                state = self.looping.step(
                    state, block_input,
                    lambda x, _c=cond_i: run(x, block, self.looping.block_mods, _c),
                    cond_i,
                )
                loop_states.append(state)
            cond_out = self.looping.embed(loops, loops, max_loops, hidden.device)
            out = run(state, self.layers[stop:], self.looping.output_mods, cond_out)
        else:
            state = run(block_input, block)
            loop_states = [state]
            for i in range(2, loops + 1):
                state = self.looping(state, block_input, lambda x: run(x, block), i, loops, max_loops)
                loop_states.append(state)
            out = run(state, self.layers[stop:])
        if not torch.jit.is_tracing() and not torch.compiler.is_compiling():
            self._loop_states = loop_states
        return BaseModelOutput(last_hidden_state=self.final_norm(out))


def build_model(cfg, encoder_dir=None, **kwargs):
    """`laya.common.build_model`, plus looped and compressed checkpoints. Parameters
    are left uninitialised for the caller's strict `load_state_dict`, as Laya does."""
    if cfg.get("compress"):
        from .compress import prepare

        plain = {key: value for key, value in cfg.items() if key != "compress"}
        return prepare(build_model(plain, encoder_dir=encoder_dir, **kwargs), cfg)
    if "loop" not in cfg:
        return common.build_model(cfg, encoder_dir=encoder_dir, **kwargs)
    config = AutoConfig.from_pretrained(encoder_dir)
    common._apply_rope_config(config)
    encoder = LoopedModernBert.build(config, cfg["loop"])
    return common.DecisionModel(encoder, cfg.get("head_layers", 2), len(cfg.get("act_costs", {})) + 1, no_init=True)


def load_any(path, loops=None):
    """`(model, tokenizer, config)` for a standard, looped or compressed checkpoint, in
    fp32 on CPU."""
    path = Path(path)
    cfg = json.loads((path / "rl_agent_config.json").read_text(encoding="utf-8"))
    if "loop" not in cfg:
        if loops not in (None, 1):
            raise ValueError(f"{path} is not a looped checkpoint")
        if not cfg.get("compress"):
            return load_checkpoint(str(path))
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    if loops is not None and "loop" in cfg:
        cfg["loop"]["loops"] = loops
    model = build_model(cfg, encoder_dir=str(path / "encoder"))
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return model.float(), AutoTokenizer.from_pretrained(path / "tokenizer"), cfg


def parse_layout(text):
    parts = tuple(int(part) for part in text.split("/"))
    if len(parts) != 3 or min(parts) < 1:
        raise ValueError(f"a layout is input/block/output, such as 3/3/4, not {text!r}")
    return parts


def source_layers(kinds, layout):
    """Which teacher layer each kept layer is copied from.

    The first and last layers stay in place. The block is spread evenly over the
    layers in between, and each slot only takes a layer of its own attention kind, so
    the encoder's global / local / local order survives, also from one loop to the next.
    """
    first, length, last = layout
    end = len(kinds) - last
    if first + length > end:
        raise ValueError(f"layout {layout} needs more layers than the teacher's {len(kinds)}")
    period = kinds.index("full_attention", 1)
    # Allow a 1-layer global input (`first == 1` when layer 0 is global) so compact
    # 5-layer layouts such as 1/3/1 work while keeping the repeating global/sliding block.
    if (first % period and not (first == 1 and kinds[0] == "full_attention")) or length % period or end % period:
        raise ValueError(f"each part of layout {layout} must start on a global attention layer")
    block = []
    for slot in range(length):
        wanted = first + (slot * (end - 1 - first) / (length - 1) if length > 1 else 0)
        # In order, and leaving enough layers for the slots still to fill.
        same = [i for i in range(max(block, default=first - 1) + 1, end - (length - 1 - slot))
                if kinds[i] == kinds[slot % period]]
        block.append(min(same, key=lambda i: abs(i - wanted)))
    return [*range(first), *block, *range(end, len(kinds))]


def from_teacher(teacher, cfg, layout, loops, per_layer=None):
    """A looped student whose every layer is a copy of a teacher layer."""
    kinds = list(teacher.encoder.config.layer_types)
    sources = source_layers(kinds, layout)
    config = AutoConfig.for_model(**{**teacher.encoder.config.to_dict(), "num_hidden_layers": len(sources),
                                     "layer_types": [kinds[i] for i in sources]})
    loop = {"start": layout[0], "length": layout[1], "loops": loops, "max_loops": loops, "source_layers": sources}
    if per_layer:
        loop["per_layer"] = dict(per_layer)
    student = common.DecisionModel(LoopedModernBert.build(config, loop), cfg.get("head_layers", 2),
                                   len(cfg.get("act_costs", {})) + 1, no_init=True)
    weights = {f"encoder.looping.{name}": value.clone() for name, value in student.encoder.looping.state_dict().items()}
    for name, value in teacher.state_dict().items():
        if name.startswith("encoder.layers."):
            layer, rest = name[len("encoder.layers."):].split(".", 1)
            if int(layer) in sources:
                weights[f"encoder.layers.{sources.index(int(layer))}.{rest}"] = value.clone()
        else:
            weights[name] = value.clone()
    student.load_state_dict(weights, strict=True)
    return student.float(), dict(cfg, loop=loop)


def graft_loop(plain, cfg, layout, loops, teacher_kinds, per_layer=None):
    """Attach a zero-initialised loop onto a trained plain 1-loop checkpoint
    (ELR Section 3.4 delayed mixed-depth schedule)."""
    first, length, last = layout
    if first + length + last != len(plain.encoder.layers):
        raise SystemExit(f"layout {layout} does not match {len(plain.encoder.layers)} layers in the starting checkpoint")
    sources = source_layers(teacher_kinds, layout)
    loop = {"start": first, "length": length, "loops": loops, "max_loops": loops, "source_layers": sources}
    if per_layer:
        loop["per_layer"] = dict(per_layer)
    student = common.DecisionModel(LoopedModernBert.build(plain.encoder.config, loop), cfg.get("head_layers", 2),
                                   len(cfg.get("act_costs", {})) + 1, no_init=True)
    weights = {f"encoder.looping.{name}": value.clone() for name, value in student.encoder.looping.state_dict().items()}
    for name, value in plain.state_dict().items():
        weights[name] = value.clone()
    student.load_state_dict(weights, strict=True)
    return student.float(), dict(cfg, loop=loop)


def resume(path, tok):
    """`(student, config)` of an earlier run of this trainer, to train further."""
    student, own, cfg = load_any(path)
    if own.get_vocab() != tok.get_vocab():
        raise SystemExit(f"{path} and the teacher have different vocabularies; both must be trimmed the same way")
    if "loop" not in cfg:
        student.encoder.loop = {}
    return student, cfg


def add_rounding(student, cfg, linear_bits, embedding_bits):
    """Train with the rounding of the served file. Layer inputs stay in float: rounded
    ones make the server and the browser disagree (see `cgtrain.compress`)."""
    from .compress import compress

    if cfg.get("compress"):
        raise SystemExit("this model is trained with rounding already; leave out the --*-bits options")
    quant = {"linear": linear_bits, "embedding": embedding_bits, "activations": False}
    student, cfg, _ = compress(student, cfg, {"quant": quant})
    return student, cfg


def as_plain(student, cfg):
    """Drop the loop: the model becomes an ordinary, shorter Laya checkpoint."""
    student.encoder.looping = None
    student.encoder.loop.update(loops=1, max_loops=1)
    return {key: value for key, value in cfg.items() if key != "loop"}


def parameter_report(model):
    """Unique weights by part. A looped layer counts once."""
    parts = {"embedding": 0, "layers": 0, "looping": 0, "head": 0}
    for name, parameter in model.named_parameters():
        part = ("embedding" if name.startswith("encoder.embeddings.") else
                "looping" if name.startswith("encoder.looping.") else
                "layers" if name.startswith("encoder.") else "head")
        parts[part] += parameter.numel()
    return {**parts, "total": sum(parts.values()), "unique_encoder_layers": len(model.encoder.layers)}


def cross_kl(target_logits, logits, mask, temperature=1.0):
    """KL from a fixed target's option distribution to ours, over each row's options."""
    target = (target_logits / temperature).masked_fill(~mask, MASKED).log_softmax(-1)
    ours = (logits / temperature).masked_fill(~mask, MASKED).log_softmax(-1)
    return (target.exp() * (target - ours) * mask).sum(-1).mean() * temperature ** 2


def hidden_loss(ours, target, attention):
    """Squared distance of the encoders' outputs over real tokens, relative to the
    size of the target."""
    keep = attention.bool()
    ours, target = ours.float()[keep], target.float()[keep]
    return (ours - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-6)


class Answers:
    """Runs a model and keeps its encoder output (and optionally per-layer outputs)
    beside the logits."""

    def __init__(self, model, capture_layers=False):
        self.model = model
        self.capture_layers = capture_layers
        self.layer_hiddens = {}
        model.encoder.register_forward_hook(lambda _m, _i, out: setattr(self, "hidden", out.last_hidden_state))
        if capture_layers:
            for idx, layer in enumerate(model.encoder.layers):
                layer.register_forward_hook(
                    lambda _m, _i, out, _idx=idx: self.layer_hiddens.__setitem__(
                        _idx, out[0] if isinstance(out, tuple) else out
                    )
                )

    def __call__(self, inputs, loops=None):
        if loops is not None:
            self.model.encoder.loop["loops"] = loops
        logits, _ = self.model(*inputs)
        if self.capture_layers:
            return logits.float(), self.hidden, dict(self.layer_hiddens)
        return logits.float(), self.hidden


TYPE_QUESTION = "clause_type"


def split_answers(rules, types, inputs, is_type):
    """Teacher answers where one model answers clause-type rows and another the rest.
    A teacher that saw more clause types need not have better decisions."""
    logits = hidden = None
    for model, rows in ((rules, ~is_type), (types, is_type)):
        if rows.any():
            part_logits, part_hidden = model([value[rows] for value in inputs])
            if logits is None:
                logits = part_logits.new_zeros(len(is_type), *part_logits.shape[1:])
                hidden = part_hidden.new_zeros(len(is_type), *part_hidden.shape[1:])
            logits[rows], hidden[rows] = part_logits, part_hidden
    return logits, hidden


def trajectory_loss(student_states, teacher_layers, loop_cfg, attention):
    """Align each loop's output `s_i` (`i = 1..k`) to the teacher layer at depth
    fraction `i/k` across the recurrent span (Dooop-style depth trajectory)."""
    sources = loop_cfg.get("source_layers")
    if not student_states or not teacher_layers or not sources:
        return None
    start, stop = loop_cfg["start"], loop_cfg["start"] + loop_cfg["length"]
    start_t = sources[start - 1]
    end_t = sources[stop] - 1
    k = len(student_states)
    total = 0.0
    for i, state in enumerate(student_states, start=1):
        target_idx = round(start_t + (i / k) * (end_t - start_t))
        total = total + hidden_loss(state, teacher_layers[target_idx], attention)
    return total / k


def step_loss(student, teacher_out, inputs, batch, loops, max_loops, args):
    """The loss of one group of rows at one loop count.

    - the real label, where a row has one
    - the teacher's answer and encoder output, when there is a teacher
    - intermediate teacher-layer trajectory alignment, when `trajectory_weight > 0`
    - the student's own answer with one loop more, when `depth_weight > 0`
    """
    mask, labelled = batch["marker_mask"], batch["labelled"]
    logits, hidden = student(inputs, loops)
    loss = logits.sum() * 0.0
    if labelled.any():
        loss = loss + args.label_weight * soft_ce_loss(logits[labelled], batch["target"][labelled], mask[labelled])
    if teacher_out is not None:
        loss = loss + args.teacher_weight * cross_kl(teacher_out[0], logits, mask, args.temperature)
        if args.hidden_weight:
            loss = loss + args.hidden_weight * hidden_loss(hidden, teacher_out[1], batch["attention_mask"])
        traj_weight = getattr(args, "trajectory_weight", 0.0)
        if traj_weight and len(teacher_out) > 2 and teacher_out[2]:
            loop_states = getattr(student.model.encoder, "_loop_states", None)
            traj = trajectory_loss(loop_states, teacher_out[2], student.model.encoder.loop, batch["attention_mask"])
            if traj is not None:
                loss = loss + traj_weight * traj
    if args.depth_weight and loops < max_loops:
        with torch.no_grad():
            deeper, _ = student(inputs, loops + 1)
        loss = loss + args.depth_weight * cross_kl(deeper, logits, mask)
    return loss


def length_batches(lengths, size, rng, pool=50):
    """Every index once, in random batches of similar length. Rows are shuffled,
    then sorted only inside pools of `pool` batches, which saves most of the padding."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), size * pool):
        chunk = sorted(order[start:start + size * pool], key=lambda i: lengths[i])
        batches += [chunk[i:i + size] for i in range(0, len(chunk), size)]
    rng.shuffle(batches)
    for batch in batches:
        # The first rows of a batch are the ones forced to one loop.
        rng.shuffle(batch)
    return batches


def train(student, teacher, tok, items, cfg, args, device, on_epoch_end, type_teacher=None):
    """AdamW, cosine schedule and clipping, as in Laya's loop. bf16 instead of Laya's
    fp16, so there is no loss scaling."""
    student.to(device).train()
    from .compress import scale_parameters

    scales = {id(parameter) for parameter in scale_parameters(student)}
    groups = {"encoder": [], "head": [], "looping": [], "scales": []}
    for name, parameter in student.named_parameters():
        kind = ("scales" if id(parameter) in scales else "looping" if ".looping." in name else
                "encoder" if name.startswith("encoder.") else "head")
        groups[kind].append(parameter)
    rates = {"encoder": args.encoder_lr, "head": args.head_lr, "looping": args.loop_lr, "scales": args.head_lr}
    # A rounding scale sits near one, and decay would pull it towards zero.
    optimizer = torch.optim.AdamW(
        [{"params": groups[k], "lr": rates[k], "weight_decay": 0.0 if k == "scales" else 0.01}
         for k in groups if groups[k]], fused=device.type == "cuda")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    capture_layers = bool(getattr(args, "trajectory_weight", 0.0)) and teacher is not None
    ours = Answers(student)
    theirs = Answers(teacher, capture_layers=capture_layers) if teacher is not None else None
    typist = Answers(type_teacher) if type_teacher is not None else None
    encoded = [encode(tok, item, cfg) for item in items]
    lengths = [len(row["ids"]) for row in encoded]
    batches = len(length_batches(lengths, args.micro_batch, random.Random(0)))
    updates = math.ceil(batches / args.grad_accum) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=1e-6)

    def slice_teacher(teacher_out, part):
        if teacher_out is None:
            return None
        if len(teacher_out) == 2:
            return (teacher_out[0][part], teacher_out[1][part])
        return (teacher_out[0][part], teacher_out[1][part], {k: v[part] for k, v in teacher_out[2].items()})

    def step(chosen):
        batch = common.collate_items([[encoded[i] for i in chosen]], tok.pad_token_id)
        batch = {name: batch[name].to(device) for name in (*INPUTS, "target")}
        batch["labelled"] = torch.tensor([items[i]["labelled"] for i in chosen], device=device)
        teacher_out = None
        if theirs is not None:
            with torch.no_grad():
                inputs = [batch[name] for name in INPUTS]
                if typist is None:
                    teacher_out = theirs(inputs)
                else:
                    is_type = torch.tensor([items[i]["qid"] == TYPE_QUESTION for i in chosen], device=device)
                    teacher_out = split_answers(theirs, typist, inputs, is_type)
        # Part of every update runs one loop beside rows at the drawn count, so the
        # fast setting is protected in each step (the paper's rank override). When
        # single_share > 0, sample the rest from 2..K so every depth gets even coverage.
        single = round(args.single_share * len(chosen)) if args.loops > 1 else 0
        low = 2 if single > 0 and args.loops > 1 else 1
        loops = int(torch.randint(low, args.loops + 1, (1,), generator=generator))
        loss = 0.0
        for part, k in ((slice(0, single), 1), (slice(single, len(chosen)), loops)):
            size = len(chosen[part])
            if size:
                rows = {name: value[part] for name, value in batch.items()}
                fixed = slice_teacher(teacher_out, part)
                loss = loss + size / len(chosen) * step_loss(
                    ours, fixed, [rows[name] for name in INPUTS], rows, k, args.loops, args)
        return loss

    for epoch in range(args.epochs):
        total, steps = 0.0, 0
        for chosen in length_batches(lengths, args.micro_batch, random.Random(args.seed + epoch)):
            window = min(args.grad_accum, batches - steps // args.grad_accum * args.grad_accum)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = step(chosen)
            (loss / window).backward()
            total, steps = total + loss.detach(), steps + 1
            if steps % args.grad_accum == 0 or steps == batches:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        mean = float(total) / steps
        print(f"epoch {epoch + 1}/{args.epochs} mean loss {mean:.4f}", flush=True)
        on_epoch_end(epoch, mean)
    student.eval()
    return updates


def split_holdout(rows, share, seed=0):
    """Set aside whole clauses of the unlabelled rows. Nobody trains on them, so they
    show how closely a small model follows its teacher on new text."""
    def clause(row):
        return row["state"].split("CLAUSE (", 1)[-1]

    clauses = sorted({clause(row) for row in rows})
    held = set(random.Random(seed).sample(clauses, round(share * len(clauses))))
    return [r for r in rows if clause(r) not in held], [r for r in rows if clause(r) in held]


def teacher_agreement(items, ours, theirs):
    """How often the small model picks its teacher's answer, and the mean KL from the
    teacher, per question. This says nothing about whether the teacher is right."""
    found = {}
    for item, (mine, _), (target, _) in zip(items, ours, theirs):
        p, q = softmax(target), softmax(mine)
        entry = found.setdefault(item["qid"], [[], []])
        entry[0].append(int(mine.argmax() == target.argmax()))
        entry[1].append(float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum()))
    result = {qid: {"same_answer": round(float(np.mean(same)), 4), "kl": round(float(np.mean(kl)), 4)}
              for qid, (same, kl) in sorted(found.items())}
    result["mean_kl"] = round(float(np.mean([entry["kl"] for entry in result.values()])), 4)
    return {"questions": len(items), **result}


def pick_loops(by_loops, margin=0.005):
    """The fewest loops whose validation loss is within `margin` of the best."""
    best = min(entry["val_loss"] for entry in by_loops.values())
    return min(k for k, entry in by_loops.items() if entry["val_loss"] <= best + margin)


def main():
    from .calibrate import calibrate, macro_loss, validation_summary
    from .train import data_files, environment, file_hash

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", required=True, help="the trained standard run to shrink and learn from")
    parser.add_argument("--type-teacher", help="another standard run that answers the clause-type questions; "
                        "--teacher then answers only the rule questions")
    parser.add_argument("--arm", required=True, help="the data the teacher was trained on")
    parser.add_argument("--layout", type=parse_layout, default=(3, 6, 1), help="input/block/output layers to keep")
    parser.add_argument("--loops", type=int, default=3, help="the most loops to train; 1 trains the plain control")
    parser.add_argument("--start", help="train this earlier run further, instead of copying layers from the teacher")
    parser.add_argument("--linear-bits", type=int, choices=(4, 8), help="train with the layers rounded to 4 or 8 bits")
    parser.add_argument("--embedding-bits", type=int, choices=(4, 8), help="train with the word table rounded")
    parser.add_argument("--transfer", nargs="*", help="unlabelled training rows for the teacher to answer "
                        "(default: build/data/distill/transfer.jsonl when it exists)")
    parser.add_argument("--name", help="run name (default: from the teacher, layout and loops)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--encoder-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--loop-lr", type=float, default=1e-3, help="rate for the weights looping adds")
    parser.add_argument("--loop-start", type=float, default=1.0, help="how strongly extra loops act before training; "
                        "0 starts them as no-ops, and one epoch left them so; 1 is about a third of a full step")
    parser.add_argument("--label-weight", type=float, default=1.0)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--hidden-weight", type=float, default=1.0)
    parser.add_argument("--trajectory-weight", type=float, default=0.0,
                        help="align intermediate loop states s_i to teacher layers along depth i/k")
    parser.add_argument("--depth-weight", type=float, default=0.5, help="pull towards one loop more")
    parser.add_argument("--per-layer", action="store_true",
                        help="add ELR Eq. 4 per-layer AdaLN + loop-gated low-rank adapters")
    parser.add_argument("--cond-dim", type=int, default=64, help="conditioning dim when --per-layer is set")
    parser.add_argument("--adapter-rank", type=int, default=32, help="low-rank adapter dim when --per-layer is set")
    parser.add_argument("--temperature", type=float, default=2.0, help="softens the teacher's answers")
    parser.add_argument("--single-share", type=float, default=0.25, help="rows of every batch forced to one loop")
    parser.add_argument("--holdout", type=float, default=0.05, help="share of transfer clauses kept out of training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only the first N labelled and N transfer rows (smoke runs)")
    args = parser.parse_args()

    teacher_dir = checkpoint_dir(args.teacher)
    device = resolve_device("auto")
    teacher, tok, cfg = load_any(teacher_dir)
    if "loop" in cfg or cfg.get("compress"):
        raise SystemExit("the teacher must be a standard checkpoint")
    type_teacher = None
    if args.type_teacher:
        type_teacher, _, type_cfg = load_any(checkpoint_dir(args.type_teacher))
        if "loop" in type_cfg or type_cfg.get("compress"):
            raise SystemExit("the clause-type teacher must be a standard checkpoint")
        if args.start or args.trajectory_weight:
            raise SystemExit("--type-teacher does not work with --start or --trajectory-weight")
    per_layer = {"cond_dim": args.cond_dim, "rank": args.adapter_rank} if args.per_layer else None
    if args.start:
        student, student_cfg = resume(checkpoint_dir(args.start), tok)
        if "loop" not in student_cfg and args.loops > 1:
            # Delayed mixed-depth training (ELR Section 3.4): graft loop onto a trained plain run.
            student, student_cfg = graft_loop(
                student, student_cfg, args.layout, args.loops,
                list(teacher.encoder.config.layer_types), per_layer=per_layer,
            )
            student.encoder.looping.start(args.loop_start)
        else:
            loop = student_cfg.get("loop") or {"max_loops": 1, "length": 0}
            args.loops, args.layout = loop["max_loops"], None
    else:
        student, student_cfg = from_teacher(teacher, cfg, args.layout, args.loops, per_layer=per_layer)
        if args.loops > 1:
            student.encoder.looping.start(args.loop_start)
    block = (student_cfg.get("loop") or {"length": 0})["length"]
    student_cfg.update(temperature=[1.0] * 3, temperature_by_options={})
    whole = not args.start and len(student.encoder.layers) == len(teacher.encoder.layers)
    sizes = {"teacher": parameter_report(teacher)}
    if args.loops == 1 and not args.start:
        student_cfg = as_plain(student, student_cfg)
    sizes["model"] = parameter_report(student)
    if args.linear_bits or args.embedding_bits:
        student, student_cfg = add_rounding(student, student_cfg, args.linear_bits, args.embedding_bits)
    if whole:
        # Nothing was removed, so the teacher is the starting point itself.
        if type_teacher is not None:
            raise SystemExit("--type-teacher needs a layout with fewer layers than the teacher")
        teacher, args.teacher_weight, args.hidden_weight = None, 0.0, 0.0

    train_path, val_path = data_files(args.arm)
    files = {train_path: read_rows(train_path)[:args.limit]}
    if args.transfer is None:
        default = BUILD / "data" / "distill" / "transfer.jsonl"
        args.transfer = [str(default)] if default.is_file() else []
    held_rows = []
    for path in [] if whole else args.transfer:
        rows, held = split_holdout([{**row, "expected": {}, "gold": {}} for row in read_rows(path)], args.holdout)
        files[Path(path)] = rows[:args.limit]
        held_rows += held[:args.limit]
    train_rows, val_rows = [row for rows in files.values() for row in rows], read_rows(val_path)
    if wrong := [r["id"] for r in train_rows if r.get("split") not in ("train", "transfer")]:
        raise SystemExit(f"rows from another split: {wrong[:5]}")
    items, val_items = build_items(tok, train_rows, cfg), build_items(tok, val_rows, cfg)
    held_items = build_items(tok, held_rows, cfg)

    if args.start:
        name = checkpoint_dir(args.start).name
    else:
        name = f"{teacher_dir.name}-l{'-'.join(str(part) for part in args.layout)}-k{args.loops}"
    if args.linear_bits or args.embedding_bits:
        name += f"-q{args.linear_bits or 'f'}e{args.embedding_bits or 'f'}"
    out_dir = BUILD / "runs" / (args.name or name)
    if args.start and out_dir.resolve() == checkpoint_dir(args.start).resolve():
        raise SystemExit("this would overwrite the run it starts from; pass --name")
    forward = torch_forward(student, device)
    served = range(1, args.loops + 1)
    curve = []

    def answers(loops):
        student.encoder.loop["loops"] = loops
        return records(val_items, run_items(forward, tok, val_items, cfg))

    def score(epoch, train_loss):
        # The kept epoch must serve every loop count, so all of them are judged.
        by_loops = {k: macro_loss(answers(k))[0] for k in served}
        loss = sum(by_loops.values()) / len(by_loops)
        curve.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": loss, "val_loss_by_loops": by_loops})
        print(f"epoch {epoch + 1}: validation loss", {k: round(v, 4) for k, v in by_loops.items()}, flush=True)
        if epoch >= 0 and loss <= min(e["val_loss"] for e in curve if e["epoch"] > 0):
            save_checkpoint(student, tok, student_cfg, str(out_dir))
            from .export import clean_tokenizer

            clean_tokenizer(out_dir)

    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
        held_answers = run_items(torch_forward(teacher, device), tok, held_items, cfg)
        if type_teacher is not None:
            type_teacher.to(device).eval().requires_grad_(False)
            typed = run_items(torch_forward(type_teacher, device), tok, held_items, cfg)
            held_answers = [t if item["qid"] == TYPE_QUESTION else r
                            for item, t, r in zip(held_items, typed, held_answers)]
    student.to(device)
    score(-1, None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    updates = train(student, teacher, tok, items, cfg, args, device, score, type_teacher)
    seconds = time.perf_counter() - started
    peak = round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None

    # Score the saved half-precision weights, which are what gets exported.
    student, _, saved = load_any(out_dir)
    student.to(device).eval()
    if args.loops == 1:
        student.encoder.loop = {}
    forward = torch_forward(student, device)
    by_loops = {}
    for k in served:
        found = answers(k)
        by_loops[k] = {"val_loss": macro_loss(found)[0], **validation_summary(found),
                       "encoder_layer_runs": len(student.encoder.layers) + (k - 1) * block}
        if held_items:
            by_loops[k]["teacher_agreement"] = teacher_agreement(
                held_items, run_items(forward, tok, held_items, cfg), held_answers)
    if args.loops > 1:
        saved["loop"]["loops"] = pick_loops(by_loops)
        (out_dir / "rl_agent_config.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")

    best = min(curve[1:], key=lambda e: e["val_loss"])
    run = {
        "kind": "looped" if args.loops > 1 else "plain", "name": out_dir.name, "teacher": str(args.teacher),
        "type_teacher": args.type_teacher, "arm": str(args.arm), "config": vars(args), "loop": saved.get("loop"), "compress": saved.get("compress"),
        "parameters": sizes,
        "file_bytes": (out_dir / "model.safetensors").stat().st_size, "updates": updates,
        "data": {str(path.relative_to(path.parents[1])): {"sha256": file_hash(path), "rows": len(rows)}
                 for path, rows in {**files, val_path: val_rows}.items()},
        "environment": environment(device), "curve": curve, "best_epoch": best["epoch"], "by_loops": by_loops,
        "seconds": round(seconds, 1), "peak_vram_gb": peak,
        "items_per_second": round(len(items) * args.epochs / seconds, 1),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    calibrate(out_dir, val_path)
    print(json.dumps({key: run[key] for key in ("name", "loop", "parameters", "file_bytes", "updates", "best_epoch",
                                                "by_loops", "seconds", "peak_vram_gb", "items_per_second")}, indent=2))


if __name__ == "__main__":
    main()
