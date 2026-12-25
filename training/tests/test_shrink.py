"""Vocabulary trimming and quantisation, on tiny made-up models."""

import json

import numpy as np
import pytest

from cgtrain import shrink

onnx = pytest.importorskip("onnx")
tokenizers = pytest.importorskip("tokenizers")

SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]


def tiny_spec():
    """A BPE tokenizer shaped like mmBERT's: Metaspace, byte fallback, ordered merges."""
    words = ["▁pay", "▁paid", "▁payment", "▁भुगतान", "▁zebra"]
    vocab = SPECIAL + [f"<0x{b:02X}>" for b in range(256)]
    vocab += sorted({c for word in words for c in word})
    merges = []
    for word in words:
        built = word[0]
        for char in word[1:]:
            if [built, char] not in merges:
                merges.append([built, char])
            built += char
            if built not in vocab:
                vocab.append(built)
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": name, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, name in enumerate(SPECIAL)],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        "post_processor": {"type": "TemplateProcessing",
                           "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                           "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
                           "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}}},
        "decoder": None,
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": {name: i for i, name in enumerate(vocab)}, "merges": merges},
    }


def trimmed(keep_words):
    spec = tiny_spec()
    vocab = spec["model"]["vocab"]
    counts = {"ours": {vocab[word]: 1 for word in keep_words}, "corpus": {vocab[w]: 1 for w in keep_words}}
    kept = shrink.choose(spec, counts, size=0, weights={"corpus": 1.0})
    small = shrink.trim_tokenizer(spec, kept)
    load = tokenizers.Tokenizer.from_str
    return spec, kept, load(json.dumps(spec)), load(json.dumps(small))


def test_kept_words_tokenise_the_same_and_map_to_the_same_rows():
    _, kept, full, small = trimmed(["▁payment", "▁भुगतान"])
    a, b = full.encode("payment भुगतान pay"), small.encode("payment भुगतान pay")
    assert a.tokens == b.tokens
    assert [kept[i] for i in b.ids] == a.ids


def test_dropped_words_split_and_never_become_unknown():
    _, _, full, small = trimmed(["▁payment"])
    assert "▁zebra" in full.encode("zebra").tokens
    pieces = small.encode("zebra").tokens
    assert "▁zebra" not in pieces and "<unk>" not in pieces
    # A character the model never had goes to its bytes, as before.
    assert "<unk>" not in small.encode("ঙ").tokens
    assert small.encode("ঙ").tokens == full.encode("ঙ").tokens


def test_the_pieces_a_word_is_built_from_are_kept():
    spec, kept, _, _ = trimmed(["▁payment"])
    names = {i: name for name, i in spec["model"]["vocab"].items()}
    assert {"▁pay", "▁paym", "▁payme", "▁paymen"} <= {names[i] for i in kept}


def test_special_tokens_bytes_and_both_scripts_stay():
    spec, kept, _, small = trimmed([])
    assert kept[:len(SPECIAL)] == list(range(len(SPECIAL)))
    assert [small.token_to_id(name) for name in SPECIAL] == list(range(len(SPECIAL)))
    assert all(spec["model"]["vocab"][f"<0x{b:02X}>"] in kept for b in range(256))
    assert small.token_to_id("भ") is not None and small.token_to_id("z") is not None


def test_trim_tokenizer_clears_baked_in_truncation_and_padding():
    spec = tiny_spec()
    spec["truncation"] = {"max_length": 48}
    spec["padding"] = {"length": 48}
    kept = list(range(len(spec["model"]["vocab"])))
    cleaned = shrink.trim_tokenizer(spec, kept)
    assert cleaned["truncation"] is None and cleaned["padding"] is None


def test_only_training_rows_choose_tokens(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "core_cuad_alea"
    folder.mkdir(parents=True)
    (folder / "train.jsonl").write_text(json.dumps({"id": "x", "split": "test", "state": "", "questions": {}}) + "\n")
    monkeypatch.setattr(shrink, "BUILD", tmp_path)
    with pytest.raises(SystemExit, match="not a training row"):
        list(shrink.our_text())


def tiny_onnx(folder):
    """Token table, then an attention-style weight behind Split and Transpose."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    table = rng.normal(size=(50, 32)).astype(np.float32)
    table[7] *= 100  # one large token must not cost the others their precision
    packed = rng.normal(size=(96, 32)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", [shrink.EMBEDDING, "input_ids"], ["x"], "embedding", axis=0),
         helper.make_node("Split", ["packed"], ["q", "k", "v"], axis=0, num_outputs=3),
         helper.make_node("Transpose", ["q"], ["qt"], perm=[1, 0]),
         helper.make_node("MatMul", ["x", "qt"], ["logits"], "project")],
        "tiny",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", "s", 32])],
        [numpy_helper.from_array(table, shrink.EMBEDDING), numpy_helper.from_array(packed, "packed")])
    (folder / "tokenizer").mkdir(parents=True)
    (folder / "rl_agent_config.json").write_text("{}")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.save(model, str(folder / "model.onnx"))


@pytest.mark.parametrize("bits,method,tolerance", [(8, "nbits", 0.02), (8, "dynamic", 0.05), (4, "nbits", 0.25)])
def test_quantised_model_keeps_its_interface_and_stays_close(tmp_path, bits, method, tolerance):
    onnxruntime = pytest.importorskip("onnxruntime")
    tiny_onnx(tmp_path / "full")
    shrink.quantise(tmp_path / "full", tmp_path / "small", bits=bits, method=method)
    ids = {"input_ids": np.array([[1, 2, 3, 9]])}
    a, b = (onnxruntime.InferenceSession(str(tmp_path / name / "model.onnx"), providers=["CPUExecutionProvider"])
            .run(["logits"], ids)[0] for name in ("full", "small"))
    assert np.abs(a - b).max() <= tolerance * np.abs(a).max()
    kinds = {i.name: i.data_type for i in onnx.load(str(tmp_path / "small" / "model.onnx")).graph.initializer}
    assert shrink.EMBEDDING not in kinds and "packed" not in kinds
    assert (tmp_path / "small" / "model.onnx.data").is_file(), "the runner refuses a folder without it"
    assert (tmp_path / "small" / "tokenizer").is_dir() and (tmp_path / "small" / "rl_agent_config.json").is_file()


def test_the_browser_gets_one_file(tmp_path):
    tiny_onnx(tmp_path / "full")
    shrink.quantise(tmp_path / "full", tmp_path / "web", single_file=True)
    assert not (tmp_path / "web" / "model.onnx.data").exists()
    model = onnx.load(str(tmp_path / "web" / "model.onnx"), load_external_data=False)
    assert all(i.data_location != onnx.TensorProto.EXTERNAL for i in model.graph.initializer)
