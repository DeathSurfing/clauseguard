"""The loop's arithmetic, on a tiny random encoder. No download, no GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cgtrain import looped  # noqa: E402
from laya import common  # noqa: E402

CFG = {"head_layers": 1, "max_len": 64, "head_max_len": 32, "act_costs": {"escalate": 0.5}}
KINDS = ["full_attention", "sliding_attention", "sliding_attention"]
WEIGHTS = SimpleNamespace(label_weight=1.0, teacher_weight=1.0, hidden_weight=1.0, depth_weight=0.0, temperature=2.0)


@pytest.fixture()
def teacher():
    from transformers import ModernBertConfig, ModernBertModel

    torch.manual_seed(0)
    # A vocabulary unlike Laya's: trimmed checkpoints must work too.
    config = ModernBertConfig(vocab_size=50, hidden_size=64, intermediate_size=96, num_hidden_layers=13,
                              num_attention_heads=4, local_attention=8, pad_token_id=0, bos_token_id=1,
                              eos_token_id=2, cls_token_id=1, sep_token_id=2, global_attn_every_n_layers=3)
    config.layer_types = [KINDS[i % 3] for i in range(13)]
    return common.DecisionModel(ModernBertModel._from_config(config, attn_implementation="sdpa"), 1, 2).eval()


@pytest.fixture()
def compact(teacher):
    model, cfg = looped.from_teacher(teacher, CFG, (3, 3, 1), 3)
    return model.eval(), cfg


@pytest.fixture()
def whole(teacher):
    model, cfg = looped.from_teacher(teacher, CFG, (3, 6, 4), 3)
    return model.eval(), cfg


def batch(rows=3, length=20):
    torch.manual_seed(1)
    ids = torch.randint(3, 50, (rows, length))
    attention = torch.ones_like(ids)
    attention[1, 12:] = 0
    markers = torch.tensor([[1, 4, 7]] * rows)
    mask = torch.ones_like(markers, dtype=torch.bool)
    mask[1, 2] = False
    return ids, attention, markers, mask, torch.zeros(rows, dtype=torch.long)


def labels(inputs, labelled=(True, True, True)):
    target = torch.eye(3)
    target[1] = torch.tensor([0.0, 1.0, 0.0])
    return {"marker_mask": inputs[3], "attention_mask": inputs[1], "target": target,
            "labelled": torch.tensor(labelled)}


def wake(model):
    """Weights as training might leave them, so the extra loops do something."""
    torch.manual_seed(3)
    for parameter in model.encoder.looping.parameters():
        torch.nn.init.normal_(parameter, std=0.2)


@pytest.mark.parametrize(("layout", "sources"), [
    ((3, 3, 4), [0, 1, 2, 3, 10, 17, 18, 19, 20, 21]),
    ((6, 3, 1), [0, 1, 2, 3, 4, 5, 6, 13, 20, 21]),
    ((3, 6, 1), [0, 1, 2, 3, 7, 10, 12, 17, 20, 21]),
    ((6, 9, 7), list(range(22))),
])
def test_layers_are_spread_and_keep_the_attention_order(layout, sources):
    kinds = [KINDS[i % 3] for i in range(22)]
    found = looped.source_layers(kinds, layout)
    assert found == sources
    assert [kinds[i] for i in found] == [KINDS[i % 3] for i in range(len(found))]


@pytest.mark.parametrize("layout", [(3, 4, 4), (4, 3, 4), (3, 3, 3), (12, 9, 4)])
def test_layouts_that_break_the_attention_order_are_refused(layout):
    with pytest.raises(ValueError):
        looped.source_layers([KINDS[i % 3] for i in range(22)], layout)


def test_with_every_layer_kept_the_model_starts_as_the_standard_one(teacher, whole):
    model, _ = whole
    with torch.no_grad():
        standard = teacher(*batch())
        for loops in (1, 2, 3):
            model.encoder.loop["loops"] = loops
            for ours, theirs in zip(model(*batch()), standard):
                assert torch.equal(ours, theirs), f"{loops} loops"


def test_one_loop_is_the_plain_stack_whatever_looping_has_learned(teacher, compact):
    model, cfg = compact
    wake(model)
    teacher.encoder.layers = torch.nn.ModuleList(teacher.encoder.layers[i] for i in cfg["loop"]["source_layers"])
    with torch.no_grad():
        plain, _ = teacher(*batch())
        model.encoder.loop["loops"] = 1
        assert torch.equal(model(*batch())[0], plain)
        model.encoder.loop["loops"] = 2
        assert not torch.allclose(model(*batch())[0], plain, atol=1e-4)


def test_looping_adds_few_weights(compact):
    model, _ = compact
    parts = looped.parameter_report(model)
    assert parts["total"] == sum(p.numel() for p in model.parameters())
    assert parts["unique_encoder_layers"] == 7
    full = sum(p.numel() for p in looped.LoopStep(768).parameters())
    assert full < 0.003 * 60e6


def test_the_plain_control_is_an_ordinary_checkpoint(teacher, compact):
    model, cfg = compact
    assert "loop" not in looped.as_plain(model, cfg)
    assert {name.split(".")[1] for name in model.state_dict() if name.startswith("encoder.")} == \
           {name.split(".")[1] for name in teacher.state_dict() if name.startswith("encoder.")}


def test_the_loss_is_zero_at_the_teacher(teacher, whole):
    model, _ = whole
    inputs = batch()
    fixed = looped.Answers(teacher)(inputs)
    unlabelled = labels(inputs, (False, False, False))
    loss = looped.step_loss(looped.Answers(model), fixed, inputs, unlabelled, 1, 3, WEIGHTS)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_unlabelled_rows_never_use_their_placeholder_target(teacher, compact):
    model, _ = compact
    inputs = batch()
    rows = labels(inputs, (True, False, True))
    before = looped.step_loss(looped.Answers(model), None, inputs, rows, 1, 3, WEIGHTS)
    rows["target"][1] = torch.tensor([1.0, 0.0, 0.0])
    assert looped.step_loss(looped.Answers(model), None, inputs, rows, 1, 3, WEIGHTS) == before


def test_depth_distillation_only_teaches_the_shallower_answer(compact):
    model, _ = compact
    wake(model)
    inputs = batch()
    ours, rows = looped.Answers(model), labels(inputs)
    distil = SimpleNamespace(**{**vars(WEIGHTS), "depth_weight": 1.0})
    with_depth = looped.step_loss(ours, None, inputs, rows, 1, 3, distil)
    assert with_depth > looped.step_loss(ours, None, inputs, rows, 1, 3, WEIGHTS)
    with_depth.backward()
    # One loop never touches the loop's weights, and the two-loop target is fixed.
    assert all(p.grad is None for p in model.encoder.looping.parameters())
    assert looped.step_loss(ours, None, inputs, rows, 3, 3, distil) == \
           looped.step_loss(ours, None, inputs, rows, 3, 3, WEIGHTS)


def test_more_loops_train_the_loop(compact):
    model, _ = compact
    inputs = batch()
    looped.step_loss(looped.Answers(model), None, inputs, labels(inputs), 3, 3, WEIGHTS).backward()
    assert model.encoder.looping.heads.weight.grad.abs().sum() > 0
    assert model.encoder.layers[4].attn.Wqkv.weight.grad.abs().sum() > 0


def test_checkpoints_survive_saving(tmp_path, teacher, compact):
    from safetensors.torch import load_file, save_file

    model, cfg = compact
    wake(model)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, tmp_path / "model.safetensors")
    model.encoder.config.save_pretrained(tmp_path / "encoder")
    loaded = looped.build_model(cfg, encoder_dir=str(tmp_path / "encoder"))
    loaded.load_state_dict(load_file(tmp_path / "model.safetensors"), strict=True)
    with torch.no_grad():
        assert torch.equal(loaded.eval()(*batch())[0], model(*batch())[0])


def test_fewest_loops_win_a_tie():
    assert looped.pick_loops({1: {"val_loss": 0.500}, 2: {"val_loss": 0.401}, 3: {"val_loss": 0.399}}) == 2
    assert looped.pick_loops({1: {"val_loss": 0.4}, 2: {"val_loss": 0.4}}) == 1


def test_batches_cover_every_row_once_with_little_padding():
    import random

    rng = random.Random(0)
    lengths = [rng.randint(50, 900) for _ in range(1003)]
    batches = looped.length_batches(lengths, 16, random.Random(1))
    assert sorted(i for batch in batches for i in batch) == list(range(1003))
    padded = sum(max(lengths[i] for i in batch) * len(batch) for batch in batches)
    assert padded < 1.1 * sum(lengths)
    assert batches != looped.length_batches(lengths, 16, random.Random(2))


def test_the_holdout_never_shares_a_clause_with_training():
    rows = [{"state": f"RULE {rule}\nCLAUSE (English): clause {i}"} for i in range(100) for rule in range(3)]
    kept, held = looped.split_holdout(rows, 0.1)
    assert (len(kept), len(held)) == (270, 30)
    texts = [{row["state"].split("CLAUSE")[1] for row in part} for part in (kept, held)]
    assert not texts[0] & texts[1]


def test_agreement_with_the_teacher():
    items = [{"qid": "decision"}] * 2
    same, other = (np.array([2.0, 0.0]), None), (np.array([0.0, 2.0]), None)
    result = looped.teacher_agreement(items, [same, other], [same, same])
    assert result["decision"]["same_answer"] == 0.5
    assert result["mean_kl"] > 0.5


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_the_starting_strength_sets_the_size_of_an_extra_loop(strength):
    torch.manual_seed(0)
    step = looped.LoopStep(8)
    step.start(strength)
    state, block_input, output = torch.randn(3, 2, 5, 8)
    with torch.no_grad():
        found = step(state, block_input, lambda entry: output, 2, 3, 3)
    # Untrained, the gate is sigmoid(0) * softplus(0): about a third.
    share = strength * 0.5 * np.log(2)
    assert torch.allclose(found, state + share * (output - state), atol=1e-6)


def test_a_run_can_be_trained_further_with_rounding(compact, tmp_path, monkeypatch):
    model, cfg = compact
    wake(model)
    vocabulary = SimpleNamespace(get_vocab=lambda: {"a": 0})
    monkeypatch.setattr(looped, "load_any", lambda path: (model, vocabulary, cfg))
    with pytest.raises(SystemExit):
        looped.resume("run", SimpleNamespace(get_vocab=lambda: {"b": 0}))
    student, own = looped.resume("run", vocabulary)
    with torch.no_grad():
        before = student(*batch())[0]
    student, own = looped.add_rounding(student, own, 8, 8)
    assert own["compress"]["quant"] == {"linear": 8, "embedding": 8, "activations": False}
    assert own["loop"] == cfg["loop"]
    with torch.no_grad():
        after = student(*batch())[0]
    assert not torch.equal(after, before)
    assert torch.allclose(after, before, atol=0.05)
    with pytest.raises(SystemExit):
        looped.add_rounding(student, own, 4, 8)


@pytest.mark.parametrize("bits", [4, 8])
def test_rounding_scales_train_without_weight_decay(teacher, bits, monkeypatch):
    model, cfg = looped.from_teacher(teacher, CFG, (3, 3, 1), 1)
    model, cfg = looped.add_rounding(model, looped.as_plain(model, cfg), bits, 8)
    seen = {}
    optimizer = torch.optim.AdamW

    def spy(groups, **options):
        seen["groups"] = groups
        return optimizer(groups, **options)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    args = SimpleNamespace(encoder_lr=1e-4, head_lr=2e-4, loop_lr=1e-3, seed=0, micro_batch=2, grad_accum=1, epochs=0)
    monkeypatch.setattr(looped, "encode", lambda tok, item, cfg: {"ids": [1, 2]})
    monkeypatch.setattr(torch.optim.lr_scheduler, "CosineAnnealingLR", lambda *_, **__: None)
    looped.train(model, None, None, [{}] * 4, cfg, args, torch.device("cpu"), None)
    scales = [g for g in seen["groups"] if g["weight_decay"] == 0.0]
    assert len(scales) == 1 and all(p.ndim == 0 or p.numel() == 1 for p in scales[0]["params"])
    counted = sum(len(g["params"]) for g in seen["groups"])
    assert counted == len(list(model.parameters())) and len(scales[0]["params"]) > 1


def test_compact_five_layer_layout_keeps_global_and_sliding_order():
    kinds = [KINDS[i % 3] for i in range(22)]
    found = looped.source_layers(kinds, (1, 3, 1))
    assert len(found) == 5 and found[0] == 0 and found[-1] == 21
    assert [kinds[i] for i in found] == ["full_attention", "full_attention", "sliding_attention",
                                         "sliding_attention", "full_attention"]


def test_per_layer_conditioning_starts_identical_at_one_loop_and_trains_adapters(teacher, tmp_path):
    from safetensors.torch import load_file, save_file

    plain, plain_cfg = looped.from_teacher(teacher, CFG, (1, 3, 1), 1)
    plain_cfg = looped.as_plain(plain, plain_cfg)
    grafted, cfg = looped.graft_loop(
        plain, plain_cfg, (1, 3, 1), 4, list(teacher.encoder.config.layer_types),
        per_layer={"cond_dim": 16, "rank": 8},
    )
    inputs = batch()
    with torch.no_grad():
        grafted.eval()
        grafted.encoder.loop["loops"] = 1
        assert torch.equal(grafted(*inputs)[0], plain.eval()(*inputs)[0])
        # Zero-init loop_start=0 means even k=4 starts identical to k=1 (exact ELR graft).
        grafted.encoder.loop["loops"] = 4
        assert torch.equal(grafted(*inputs)[0], plain(*inputs)[0])

    # Trajectory distillation + label loss gives non-zero gradients to per-layer adapters.
    grafted.train()
    grafted.encoder.looping.start(0.5)
    theirs = looped.Answers(teacher, capture_layers=True)
    with torch.no_grad():
        teacher_out = theirs(inputs)
    w = SimpleNamespace(**{**vars(WEIGHTS), "trajectory_weight": 1.0, "hidden_weight": 0.0})
    loss = looped.step_loss(looped.Answers(grafted), teacher_out, inputs, labels(inputs), 3, 4, w)
    loss.backward()
    assert grafted.encoder.looping.block_mods[0].adapter_gate.weight.grad.abs().sum() > 0
    assert grafted.encoder.looping.output_mods[0].to_mod.weight.grad.abs().sum() > 0

    # Round-trip safetensors save & reload.
    wake(grafted)
    save_file({k: v.contiguous() for k, v in grafted.state_dict().items()}, tmp_path / "model.safetensors")
    grafted.encoder.config.save_pretrained(tmp_path / "encoder")
    reloaded = looped.build_model(cfg, encoder_dir=str(tmp_path / "encoder"))
    reloaded.load_state_dict(load_file(tmp_path / "model.safetensors"), strict=True)
    with torch.no_grad():
        grafted.eval().encoder.loop["loops"] = 3
        reloaded.eval().encoder.loop["loops"] = 3
        assert torch.equal(reloaded(*inputs)[0], grafted(*inputs)[0])


def test_each_teacher_answers_only_its_own_questions(teacher, compact):
    rules, types = looped.Answers(teacher), looped.Answers(compact[0])
    inputs, is_type = batch(), torch.tensor([True, False, True])
    teacher.eval(), compact[0].eval()
    with torch.no_grad():
        logits, hidden = looped.split_answers(rules, types, inputs, is_type)
        by_rules, by_types = rules(inputs), types(inputs)
    assert torch.allclose(logits[1], by_rules[0][1], atol=1e-5) and torch.allclose(hidden[1], by_rules[1][1], atol=1e-5)
    assert torch.allclose(logits[is_type], by_types[0][is_type], atol=1e-5)
    assert not torch.allclose(logits[0], by_rules[0][0], atol=1e-5)
    with torch.no_grad():
        only_rules = looped.split_answers(rules, types, inputs, torch.zeros(3, dtype=torch.bool))
    assert torch.allclose(only_rules[0], by_rules[0], atol=1e-5)
