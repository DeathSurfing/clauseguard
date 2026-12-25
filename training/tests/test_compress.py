"""Compression on small modules. The checks against a real checkpoint are in the
module's own measurements, because they need a 1.3 GB download."""

import numpy as np
import pytest
import torch
from torch import nn

from cgtrain import compress as C


@pytest.mark.parametrize("bits", [4, 8])
def test_gradients_are_the_papers(bits):
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    x = torch.tensor([low - 3.0, -1.3, 0.4, high + 2.0], requires_grad=True)
    step = torch.tensor(1.0, requires_grad=True)
    q = C.levels(x, step, bits) * step
    assert q.tolist() == [low, -1, 0, high]
    grads = [torch.autograd.grad(q[i], step, retain_graph=True)[0].item() for i in range(4)]
    assert grads == pytest.approx([low, -1 + 1.3, 0 - 0.4, high])
    assert torch.autograd.grad(q.sum(), x)[0].tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("factor, activations", [(1.0, True), (0.8, True), (0.8, False)])
def test_onnx_runtime_multiplies_as_training_does(bits, factor, activations, tmp_path):
    """The point of the module: the served product equals the trained one."""
    import onnx
    import onnxruntime
    from onnx import helper, numpy_helper

    torch.manual_seed(0)
    layer = nn.Linear(100, 48, bias=False)
    model = nn.Sequential(layer)
    C.quantise(model, linear=bits, activations=activations)
    layer.parametrizations.weight[0].factor.data.fill_(factor)
    x = torch.randn(2, 7, 100)
    with torch.no_grad():
        trained = model(x).numpy()
        unrounded = (x @ layer.parametrizations.weight.original.T).numpy()
    packed = C.bake(model)
    assert not list(model.parameters())[0].isnan().any() and len(packed) == 1
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])], "g",
        [helper.make_tensor_value_info("x", 1, [2, 7, 100])], [helper.make_tensor_value_info("y", 1, [2, 7, 48])],
        [numpy_helper.from_array(layer.weight.detach().numpy().T.copy(), "w")])
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(path))
    assert C.store_packed(path, packed) == 1
    assert (tmp_path / "model.onnx.data").exists()  # ClauseGuard will not load a folder without it
    served = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]
    assert np.abs(served - trained).max() < 0.02 * np.abs(unrounded - trained).max() + 1e-5


@pytest.mark.parametrize("bits", [4, 8])
def test_onnx_runtime_reads_the_table_as_training_does(bits, tmp_path):
    import onnx
    import onnxruntime
    from onnx import helper, numpy_helper

    torch.manual_seed(0)
    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.embeddings = nn.Module()
    table = model.encoder.embeddings.tok_embeddings = nn.Embedding(50, 64)
    C.quantise(model, embedding=bits)
    table.quant_factor.data.fill_(0.9)
    ids = torch.tensor([[0, 7, 49], [3, 3, 1]])
    trained = table(ids).detach().numpy()
    packed = C.bake(model)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["w", "ids"], ["y"])], "g",
        [helper.make_tensor_value_info("ids", 7, [2, 3])], [helper.make_tensor_value_info("y", 1, [2, 3, 64])],
        [numpy_helper.from_array(table.weight.detach().numpy(), "w")])
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(path))
    C.store_packed(path, packed)
    served = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"ids": ids.numpy()})[0]
    np.testing.assert_allclose(served, trained, atol=1e-6)


def test_a_missing_weight_stops_the_export(tmp_path):
    import onnx
    from onnx import helper

    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", 1, [1])], [helper.make_tensor_value_info("y", 1, [1])])
    onnx.save(helper.make_model(graph), str(tmp_path / "model.onnx"))
    model = nn.Sequential(nn.Linear(32, 32, bias=False))
    with pytest.raises(RuntimeError, match="0 of 1"):
        C.store_packed(tmp_path / "model.onnx", C.bake(C.quantise(model, linear=8)))


@pytest.mark.parametrize("kind,ranks", [(C.TTLinear, [24, 96, 8]), (C.LowRankLinear, [96])])
def test_full_rank_factors_reproduce_a_linear_layer(kind, ranks):
    torch.manual_seed(0)
    old = nn.Linear(96, 24 * 48)
    if kind is C.TTLinear:
        ranks = [C.split_size(old.out_features)[1], 96, C.split_size(96)[1]]
    new = kind(96, old.out_features, ranks, True)
    new.fit(old.weight)
    new.bias.data.copy_(old.bias)
    x = torch.randn(3, 5, 96)
    torch.testing.assert_close(new(x), old(x), atol=1e-4, rtol=1e-4)
    assert C.error(new, old.weight) < 1e-6


def test_ranks_follow_the_size_asked_for():
    for kind, cls in (("tt", C.TTLinear), ("lowrank", C.LowRankLinear)):
        for shape in ((768, 2304), (768, 768), (1152, 768)):
            layer = cls(*shape, C.ranks_for(kind, *shape, 0.25), False)
            size = sum(p.numel() for p in layer.parameters())
            assert size == pytest.approx(0.25 * shape[0] * shape[1], rel=0.02)


def test_ttm_table_at_full_rank_and_with_padding():
    torch.manual_seed(0)
    table = torch.randn(115, 48)
    rows, columns = C.row_factors(115), [2, 4, 6]
    assert np.prod(rows) >= 115
    full = C.TTMEmbedding(rows, columns, [999, 999])
    full.fit(table)
    ids = torch.arange(115).view(5, 23)
    torch.testing.assert_close(full(ids), table[ids], atol=1e-4, rtol=1e-4)
    errors = []
    for rank in (2, 5, 8):
        part = C.TTMEmbedding(rows, columns, [rank, rank])
        part.fit(table)
        errors.append(C.error(part, table))
    assert errors == sorted(errors, reverse=True) and errors[0] < 1


@pytest.mark.parametrize("rows", [256_000, 48_000, 48_123, 32_000])
def test_row_factors_pad_little(rows):
    product = int(np.prod(C.row_factors(rows)))
    assert rows <= product <= rows * 1.01


def test_column_factors_multiply_to_the_width():
    assert C.column_factors(768) == [8, 8, 12]


def test_states_are_matched_with_the_teacher_layer_they_stand_for():
    assert C.match_states(4) == [0, 1, 2, 3, 4]
    # Layers 3 to 8 are gone: the state after student layer 2 feeds teacher layer 9.
    assert C.match_states(12, sources=[0, 1, 2, 9, 10, 11]) == [0, 1, 2, 9, 10, 11, 12]
    loop = {"start": 3, "length": 3, "loops": 2, "source_layers": [0, 1, 2, 3, 10, 17, 18, 19, 20, 21]}
    match = C.match_states(22, loop=loop)
    assert match == [0, 1, 2, 3, None, None, 11, None, None, 18, 19, 20, 21, 22]
    assert len(C.match_states(22, loop=loop, loops=1)) == 11
    assert C.stages(match)[:5] == [0, 1, 2, 3, 6] and C.stages(match)[-1] == "all"


def test_stage_losses_grow_stage_by_stage_and_vanish_for_a_copy():
    torch.manual_seed(0)
    teacher = [torch.randn(2, 5, 8) for _ in range(4)]
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
    logits, options = torch.randn(2, 3), torch.tensor([[True, True, True], [True, True, False]])
    match = C.match_states(3)
    same = [C.stage_loss(s, teacher, teacher, match, mask).item() for s in (0, 1, 3)]
    assert same == pytest.approx([0, 0, 0], abs=1e-5)
    padded = [t + (1 - mask)[..., None] * 9.0 for t in teacher]
    assert C.stage_loss(3, padded, teacher, match, mask).item() == pytest.approx(0, abs=1e-5)
    student = [t + 1 for t in teacher]
    losses = [C.stage_loss(s, student, teacher, match, mask).item() for s in (0, 1, 2, 3)]
    assert losses == sorted(losses) and losses[0] > 0
    final = C.stage_loss("all", student, teacher, match, mask, logits=(logits, logits, options))
    assert final.item() > losses[-1]
    maps = [(torch.full((2, 1, 5, 5), 0.2),) * 2] * 3
    assert C.stage_loss(1, student, teacher, match, mask, attentions=maps).item() == pytest.approx(
        losses[1] + np.log(5), rel=1e-4)


def test_scales_and_weights_both_learn():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    C.quantise(model, linear=4)
    x, target = torch.randn(256, 64), torch.randn(256, 64) * 0.1
    assert len(C.scale_parameters(model)) == 1
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    losses = []
    for _ in range(60):
        loss = (model(x) - target).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    assert C.scale_parameters(model)[0].item() != 1.0


def head_layer():
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
    model = nn.Module()
    model.head = nn.ModuleList([layer])
    return model, layer, torch.randn(2, 5, 48), torch.tensor([[False] * 5, [False] * 3 + [True] * 2])


@pytest.mark.parametrize("kind", ["tt", "lowrank"])
def test_a_factorised_head_layer_runs_in_eval_mode(kind):
    """PyTorch's inference shortcut reads weights that a factorised layer has not got."""
    model, layer, x, pad = head_layer()
    C.factorise(model, {"linear": {"kind": kind, "share": 0.5}}, fit=True)
    trained = layer.train()(x, src_key_padding_mask=pad)
    with torch.no_grad():
        served = layer.eval()(x, src_key_padding_mask=pad)
    torch.testing.assert_close(served[~pad], trained[~pad])


def test_only_inputs_rounded_in_training_are_rounded_when_served():
    """`nn.MultiheadAttention` never calls `out_proj`, so a hook there would do nothing."""
    model, layer, x, pad = head_layer()
    C.quantise(model, linear=8)
    seen = []
    real = C.fake_activations
    C.fake_activations = lambda x: seen.append(1) or real(x)
    try:
        layer(x, src_key_padding_mask=pad)
    finally:
        C.fake_activations = real
    packed = C.bake(model)
    assert len(packed) == 4 and len(seen) >= sum(entry["activations"] for entry in packed) == 3


def test_the_loop_step_stays_in_float():
    """At a fixed loop count the exporter folds it into constants, so there would be
    no rounded weight left to find in the graph."""
    from cgtrain.looped import LoopStep

    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.looping = LoopStep(64)
    model.encoder.layer = nn.Linear(64, 64, bias=False)
    C.quantise(model, linear=4, activations=False)
    assert [entry["width"] for entry in C.bake(model)] == [64]
    assert not any(C.parametrize.is_parametrized(m) for m in model.encoder.looping.modules())
