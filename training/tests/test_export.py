"""Exports of a looped checkpoint. A tiny random model, on the CPU, no download."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from cgtrain import export, looped  # noqa: E402
from cgtrain.predict import refuse_final  # noqa: E402
from test_looped import batch, compact, teacher, wake  # noqa: E402,F401

NAMES = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]


@pytest.mark.parametrize("loops", [1, 3])
def test_the_graph_gives_the_answers_of_the_loop_it_was_made_from(compact, tmp_path, loops):  # noqa: F811
    import onnxruntime

    model, _ = compact
    wake(model)
    model.encoder.loop["loops"] = loops
    inputs = batch()
    path = tmp_path / "model.onnx"
    torch.onnx.export(model, inputs, str(path), input_names=NAMES, output_names=["logits", "act_logits"],
                      dynamo=True, opset_version=18, verbose=False)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    taken = {i.name for i in session.get_inputs()}
    found = session.run(None, {n: t.numpy() for n, t in zip(NAMES, inputs) if n in taken})
    with torch.no_grad():
        expected = model(*inputs)
        model.encoder.loop["loops"] = 4 - loops
        other = model(*inputs)
    valid = inputs[3].numpy()
    assert np.abs(found[0] - expected[0].numpy())[valid].max() < 1e-4
    # The two loop counts differ, so a graph of the wrong one would be caught.
    assert np.abs(other[0].numpy() - expected[0].numpy())[valid].max() > 1e-2


def test_a_copy_for_one_loop_count_gets_that_counts_temperatures(tmp_path, monkeypatch):
    source = tmp_path / "run"
    for folder in ("encoder", "tokenizer"):
        (source / folder).mkdir(parents=True)
        (source / folder / "config.json").write_text("{}", encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"weights")
    original = {"loop": {"loops": 3, "max_loops": 3}, "temperature": [1, 1, 1], "temperature_by_options": {}}
    (source / "rl_agent_config.json").write_text(json.dumps(original), encoding="utf-8")
    (source / "calibration-k2.json").write_text(
        json.dumps({"temperature": [2, 2, 2], "temperature_by_options": {"noul:2": 2}}), encoding="utf-8")
    monkeypatch.setattr(export, "BUILD", tmp_path / "build")
    monkeypatch.setattr(export, "checkpoint_dir", lambda name: source)
    monkeypatch.setattr(export, "calibration_file", lambda name, loops: source / f"calibration-k{loops}.json")

    target = export.at_loops("run", 2)
    cfg = json.loads((target / "rl_agent_config.json").read_text(encoding="utf-8"))
    assert cfg["loop"]["loops"] == 2
    assert cfg["temperature"] == [2, 2, 2] and cfg["temperature_by_options"] == {"noul:2": 2}
    assert (target / "model.safetensors").read_bytes() == b"weights"
    # The run itself is untouched.
    assert json.loads((source / "rl_agent_config.json").read_text(encoding="utf-8")) == original


def test_the_pinned_exporter_builds_looped_checkpoints():
    assert export.exporter().build_model is looped.build_model


@pytest.mark.parametrize("split", ["test", "heldout_synthetic", "external_type_test"])
def test_exports_do_not_read_the_final_splits(split):
    with pytest.raises(SystemExit):
        refuse_final(f"build/data/eval/{split}.jsonl")


def test_a_compressed_looped_checkpoint_is_rebuilt_from_its_config(compact, tmp_path):  # noqa: F811
    from cgtrain import compress

    model, cfg = compact
    wake(model)
    model, cfg, _ = compress.compress(model, cfg, {"quant": {"linear": 4, "embedding": 8, "activations": False}})
    model.encoder.config.save_pretrained(tmp_path)
    rebuilt = looped.build_model(cfg, encoder_dir=str(tmp_path))
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(rebuilt.float().eval()(*batch())[0], model.eval()(*batch())[0])


def test_clean_tokenizer_strips_baked_in_truncation_and_padding(tmp_path):
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    tok_path = tok_dir / "tokenizer.json"
    tok_path.write_text(json.dumps({"truncation": {"max_length": 48}, "padding": {"length": 48}, "model": {}}),
                        encoding="utf-8")
    assert export.clean_tokenizer(tmp_path) is True
    cleaned = json.loads(tok_path.read_text(encoding="utf-8"))
    assert cleaned["truncation"] is None and cleaned["padding"] is None
    assert export.clean_tokenizer(tmp_path) is False


@pytest.mark.parametrize("loops", [1, 3])
def test_per_layer_looped_graph_exports_to_onnx_cleanly(teacher, tmp_path, loops):  # noqa: F811
    import onnxruntime

    model, _ = looped.from_teacher(
        teacher, {"head_layers": 1, "max_len": 64, "head_max_len": 32, "act_costs": {"escalate": 0.5}},
        (1, 3, 1), 3, per_layer={"cond_dim": 16, "rank": 8},
    )
    wake(model)
    model.eval().encoder.loop["loops"] = loops
    inputs = batch()
    path = tmp_path / "model.onnx"
    torch.onnx.export(model, inputs, str(path), input_names=NAMES, output_names=["logits", "act_logits"],
                      dynamo=True, opset_version=18, verbose=False)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    taken = {i.name for i in session.get_inputs()}
    found = session.run(None, {n: t.numpy() for n, t in zip(NAMES, inputs) if n in taken})
    with torch.no_grad():
        expected = model(*inputs)
    valid = inputs[3].numpy()
    assert np.abs(found[0] - expected[0].numpy())[valid].max() < 1e-4
