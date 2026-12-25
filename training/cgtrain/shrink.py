"""Make a Laya checkpoint small enough for an ordinary office computer.

    python -m cgtrain.shrink vocab core build/shrink/core-48k
    python -m cgtrain.export build/shrink/core-48k
    python -m cgtrain.shrink quantise build/onnx/core-48k build/onnx/core-48k-int8 --bits 8

`vocab` drops tokens that English, Hindi and Hinglish contracts hardly ever use.
The table for all 256,000 tokens is 61% of the model. `quantise` stores the
remaining weights in 8 or 4 bits. Both write folders that ClauseGuard loads as
they are.

Trimming never changes text whose tokens were all kept: the tokens are the same
ones, with the same vectors. Other text splits into smaller pieces.
"""

import argparse
import json
import logging
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .laya_src import BUILD, base_checkpoint, checkpoint_dir

OUT = BUILD / "shrink"
COUNTS = OUT / "counts.json"
DEFAULT_SIZE = 48_000
EMBEDDING = "encoder.embeddings.tok_embeddings.weight"
CORPUS_CHARS = 20_000_000

# Only token counts leave these texts, never the texts. `weight` is how much a
# corpus counts in the ranking. Hinglish spelling varies most, so it gets the most.
CORPORA = {
    "alea": {
        "repo": "alea-institute/alea-clause-type", "revision": "59660584fe9a773b8071b94a926e8eaf95925525",
        "licence": "CC BY 4.0", "weight": 0.35, "what": "US contract sections, training contracts only",
    },
    "indian_law": {
        "repo": "GSMS-B/Indian-Legal-QA-BNS-BNSS-BSA", "revision": "5aae2c71ef9d369df663ff32b4c73e98982c00b2",
        "licence": "Apache-2.0", "weight": 0.10, "what": "questions on Indian statutes, in English",
    },
    "english": {
        "repo": "wikimedia/wikipedia", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "licence": "CC BY-SA 3.0", "weight": 0.10, "what": "Simple English Wikipedia, 20231101",
    },
    "hindi": {
        "repo": "wikimedia/wikipedia", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "licence": "CC BY-SA 3.0", "weight": 0.30, "what": "Hindi Wikipedia, 20231101",
    },
    "hinglish": {
        "repo": "findnitai/english-to-hinglish", "revision": "f59272a5ecb0d8e98daf661330a8daa890d59994",
        "licence": "Apache-2.0", "weight": 0.40, "what": "everyday sentences in Hinglish",
    },
}


# --- choosing tokens --------------------------------------------------------


def _download(name, filename):
    from huggingface_hub import hf_hub_download

    source = CORPORA[name]
    return hf_hub_download(source["repo"], filename, repo_type="dataset", revision=source["revision"])


def _wikipedia(name, filename):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(_download(name, filename)).iter_batches(256, columns=["text"]):
        yield from batch.column(0).to_pylist()


def _alea():
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq

    from .data import external_split

    root = snapshot_download(CORPORA["alea"]["repo"], repo_type="dataset", revision=CORPORA["alea"]["revision"],
                             allow_patterns=["*.parquet"])
    for path in sorted(Path(root).rglob("*.parquet")):
        for row in pq.read_table(path, columns=["text", "group_id"]).to_pylist():
            start = re.search(r"^\[1\] ", row["text"], re.M)
            if start and external_split("alea:" + row["group_id"]) == "train":
                yield row["text"][start.start():]


def corpus(name):
    if name == "alea":
        yield from _alea()
    elif name == "hindi":
        yield from _wikipedia(name, "20231101.hi/train-00000-of-00002.parquet")
    elif name == "english":
        yield from _wikipedia(name, "20231101.simple/train-00000-of-00001.parquet")
    elif name == "indian_law":
        for line in open(_download(name, "bns_bnss_bsa_combined_legal_qa.jsonl"), encoding="utf-8"):
            row = json.loads(line)
            yield row["question"] + "\n" + row["answer"]
    elif name == "hinglish":
        for line in open(_download(name, "hinglish_upload_v1.json"), encoding="utf-8"):
            yield json.loads(line)["translation"]["hi_ng"]


def our_text(arm="core_cuad_alea"):
    """The playbook and the training split. Every token in them is kept."""
    from . import playbook

    yield (playbook.REPO / "playbooks" / "indic_legal.yaml").read_text(encoding="utf-8")
    with open(BUILD / "data" / arm / "train.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] != "train":
                raise SystemExit(f"{row['id']} is not a training row")
            yield row["state"]
            yield json.dumps(row["questions"], ensure_ascii=False)


def count(tokenizer, texts, limit=CORPUS_CHARS):
    counts, batch, seen = Counter(), [], 0
    for text in texts:
        batch.append(text[:20_000])
        seen += len(batch[-1])
        if len(batch) == 512 or seen >= limit:
            for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
                counts.update(encoding.ids)
            batch = []
        if seen >= limit:
            break
    for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
        counts.update(encoding.ids)
    return counts


def token_counts():
    """Counts per corpus with the full vocabulary, built once."""
    if not COUNTS.is_file():
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(base_checkpoint() / "tokenizer" / "tokenizer.json"))
        counts = {name: count(tokenizer, corpus(name)) for name in CORPORA}
        counts["ours"] = count(tokenizer, our_text())
        COUNTS.parent.mkdir(parents=True, exist_ok=True)
        COUNTS.write_text(json.dumps({"corpora": CORPORA, "counts": counts}), encoding="utf-8")
    saved = json.loads(COUNTS.read_text(encoding="utf-8"))["counts"]
    return {name: {int(k): v for k, v in entry.items()} for name, entry in saved.items()}


def needed_character(char):
    """Characters any English, Hindi or Hinglish contract may use, however rarely."""
    code = ord(char)
    return (code < 0x250                      # Latin with accents, digits, punctuation
            or 0x0900 <= code <= 0x097F       # Devanagari
            or 0x2000 <= code <= 0x20CF       # dashes, quotes, joiners, currency signs
            or code in (0x2581, 0x2116, 0x2122, 0x0964, 0x0965))


def merge_steps(token, ranks):
    """The pieces BPE builds on its way to `token`, or None if it never gets there."""
    parts, steps = list(token), []
    while len(parts) > 1:
        best = min(range(len(parts) - 1), key=lambda i: ranks.get((parts[i], parts[i + 1]), float("inf")))
        if (parts[best], parts[best + 1]) not in ranks:
            return None
        parts[best:best + 2] = [parts[best] + parts[best + 1]]
        steps.append(parts[best])
    return steps


def choose(spec, counts, size, weights=None):
    """The ids to keep, in ascending order.

    A token needs every piece BPE goes through to build it. Without them the
    merges stop early and even common text would tokenise differently.
    """
    model = spec["model"]
    vocab = model["vocab"]
    names = {i: name for name, i in vocab.items()}
    ranks = {tuple(pair): i for i, pair in enumerate(model["merges"])}
    keep = {entry["id"] for entry in spec["added_tokens"]}
    keep |= {i for name, i in vocab.items()
             if re.fullmatch(r"<0x[0-9A-F]{2}>", name) or (len(name) == 1 and needed_character(name))}

    def add(token):
        if token in keep:
            return
        name = names[token]
        steps = merge_steps(name, ranks)
        keep.update(vocab[piece] for piece in [name, *name, *(steps or [])] if piece in vocab)

    for token in counts.get("ours", {}):
        add(token)
    weights = weights or {name: source["weight"] for name, source in CORPORA.items()}
    score = Counter()
    for name, weight in weights.items():
        total = sum(counts[name].values())
        for token, n in counts[name].items():
            score[token] += weight * n / total
    for token, _ in sorted(score.items(), key=lambda entry: (-entry[1], entry[0])):
        if len(keep) >= size:
            break
        add(token)
    return sorted(keep)


def trim_tokenizer(spec, kept):
    """`spec` with only the `kept` ids, renumbered without gaps in the same order.

    Special tokens hold the lowest ids and all stay, so their ids do not move.
    """
    new_id = {old: new for new, old in enumerate(kept)}
    model = spec["model"]
    vocab = {name: new_id[i] for name, i in model["vocab"].items() if i in new_id}
    merges = [pair for pair in model["merges"]
              if pair[0] in vocab and pair[1] in vocab and pair[0] + pair[1] in vocab]
    added = [dict(entry, id=new_id[entry["id"]]) for entry in spec["added_tokens"]]
    out = dict(spec, truncation=None, padding=None, added_tokens=added,
               model=dict(model, vocab=vocab, merges=merges))
    for token in (out.get("post_processor") or {}).get("special_tokens", {}).values():
        if any(new_id.get(i) != i for i in token["ids"]):
            raise ValueError("a special token changed its id")
    return out


def trim(checkpoint, out_dir, size=DEFAULT_SIZE):
    from safetensors.torch import load_file, save_file

    source, out_dir = checkpoint_dir(checkpoint), Path(out_dir)
    spec = json.loads((source / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
    weights = load_file(str(source / "model.safetensors"))
    before = weights[EMBEDDING].shape[0]
    if len(spec["model"]["vocab"]) != before:
        raise SystemExit("the tokenizer and the embedding table have different sizes")
    kept = choose(spec, token_counts(), size)

    shutil.copytree(source, out_dir, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("model.safetensors", "tokenizer.json", "*.onnx*"))
    weights[EMBEDDING] = weights[EMBEDDING][kept].clone().contiguous()
    save_file(weights, str(out_dir / "model.safetensors"))
    (out_dir / "tokenizer" / "tokenizer.json").write_text(
        json.dumps(trim_tokenizer(spec, kept), ensure_ascii=False), encoding="utf-8", newline="\n")
    config_path = out_dir / "encoder" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["vocab_size"] = len(kept)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    record = {"from": str(checkpoint), "vocabulary_before": before, "vocabulary": len(kept),
              "corpora": CORPORA, "kept_ids": kept}
    (out_dir / "vocab.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    return {"out": str(out_dir), "vocabulary": len(kept),
            "bytes": sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())}


# --- quantisation -----------------------------------------------------------


def fold_constants(model):
    """Compute `Split` and `Transpose` of constants now. PyTorch leaves the head's
    attention weights behind those two, where the quantiser cannot see them."""
    from onnx import numpy_helper

    graph = model.graph
    constants = {i.name: i for i in graph.initializer}
    changed = True
    while changed:
        changed = False
        for node in list(graph.node):
            if node.op_type not in ("Split", "Transpose") or node.input[0] not in constants:
                continue
            if any(name not in constants for name in node.input if name):
                continue
            value = numpy_helper.to_array(constants[node.input[0]])
            if value.ndim != 2:
                continue
            attributes = {a.name: a for a in node.attribute}
            if node.op_type == "Transpose":
                parts = [value.transpose(list(attributes["perm"].ints))]
            else:
                axis = attributes["axis"].i if "axis" in attributes else 0
                if len(node.input) > 1:
                    cuts = np.cumsum(numpy_helper.to_array(constants[node.input[1]]))[:-1]
                    parts = np.split(value, cuts, axis)
                else:
                    parts = np.split(value, len(node.output), axis)
            for name, part in zip(node.output, parts):
                constants[name] = numpy_helper.from_array(np.ascontiguousarray(part), name)
                graph.initializer.append(constants[name])
            graph.node.remove(node)
            changed = True
    drop_unused(graph)


def drop_unused(graph):
    used = {name for node in graph.node for name in node.input}
    for initializer in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(initializer)


def quantise_embedding(model):
    """Store the token table as int8 with one scale per token, in standard ONNX.

    ONNX Runtime's own int8 mode uses one scale for the whole table, which is
    coarse, and its 4-bit one is a contrib operator.
    """
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    node = next(n for n in graph.node if n.op_type == "Gather" and n.input[0] == EMBEDDING)
    table = numpy_helper.to_array(next(i for i in graph.initializer if i.name == EMBEDDING)).astype(np.float32)
    scale = np.maximum(np.abs(table).max(axis=1, keepdims=True), 1e-9) / 127
    packed = np.clip(np.rint(table / scale), -127, 127).astype(np.int8)
    graph.initializer.extend([numpy_helper.from_array(packed, EMBEDDING + "_int8"),
                              numpy_helper.from_array(scale.astype(np.float32), EMBEDDING + "_scale")])
    ids, out, at = node.input[1], node.output[0], list(graph.node).index(node)
    row, real, scaled = "embedding_row_int8", "embedding_row_float", "embedding_row_scale"
    graph.node.remove(node)
    for new in reversed([
        helper.make_node("Gather", [EMBEDDING + "_int8", ids], [row], "embedding_int8", axis=0),
        helper.make_node("Cast", [row], [real], "embedding_cast", to=TensorProto.FLOAT),
        helper.make_node("Gather", [EMBEDDING + "_scale", ids], [scaled], "embedding_scale", axis=0),
        helper.make_node("Mul", [real, scaled], [out], "embedding_restore"),
    ]):
        graph.node.insert(at, new)
    drop_unused(graph)


def quantise(onnx_dir, out_dir, bits=8, method="auto", block_size=32, single_file=False, accuracy_level=1):
    """The runner wants `model.onnx` plus `model.onnx.data`, and maps the second
    from disk, so token rows no clause uses stay out of memory. The browser
    worker takes one file. `accuracy_level=1` keeps activations in float32 so
    batched server inference and single-row on-device inference agree."""
    import onnx

    source, out_dir = Path(onnx_dir), Path(out_dir)
    model = onnx.load(str(source / "model.onnx"))
    ports = [(p.name, p.type.tensor_type.elem_type) for p in [*model.graph.input, *model.graph.output]]
    del model.graph.value_info[:]
    fold_constants(model)
    quantise_embedding(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "model.onnx"
    method = "nbits" if method == "auto" else method
    if method == "dynamic":
        if bits != 8:
            raise SystemExit("dynamic quantisation is 8-bit only")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        with tempfile.TemporaryDirectory() as folder:
            staged = Path(folder) / "model.onnx"
            onnx.save(model, str(staged))
            quantize_dynamic(staged, target, op_types_to_quantize=["MatMul"], per_channel=True,
                             weight_type=QuantType.QInt8)
    else:
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

        logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
        # Level 1 keeps activations in float32 (no batch-vs-single-row drift);
        # level 4 quantises activations to int8 dynamically.
        config = DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True,
                                              accuracy_level=accuracy_level, bits=bits)
        quantiser = MatMulNBitsQuantizer(model, algo_config=config)
        quantiser.process()
        quantiser.model.save_model_to_file(str(target), use_external_data_format=False)

    written = onnx.load(str(target))
    if ports != [(p.name, p.type.tensor_type.elem_type) for p in [*written.graph.input, *written.graph.output]]:
        raise SystemExit("quantisation changed the model's inputs or outputs")
    weights = out_dir / "model.onnx.data"
    weights.unlink(missing_ok=True)  # onnx appends to an existing file
    if not single_file:
        onnx.save(written, str(target), save_as_external_data=True, location=weights.name)
    shutil.copytree(source / "tokenizer", out_dir / "tokenizer", dirs_exist_ok=True)
    from .export import clean_tokenizer

    clean_tokenizer(out_dir)
    for name in ("rl_agent_config.json", "vocab.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, out_dir / name)
    record = {"bits": bits, "method": method, "block_size": block_size if method == "nbits" else None,
              "accuracy_level": accuracy_level if method == "nbits" else None,
              "embedding": "int8 per token", "model_bytes": sum(f.stat().st_size for f in out_dir.glob("model.onnx*")),
              "bytes": sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())}
    (out_dir / "quantised.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"out": str(out_dir), **record}


# --- measuring --------------------------------------------------------------


def compare_tokens(trimmed_dir, texts, full=None):
    """How often the trimmed tokenizer gives the same tokens, and how many more it needs."""
    from tokenizers import Tokenizer

    full = full or Tokenizer.from_file(str(base_checkpoint() / "tokenizer" / "tokenizer.json"))
    small = Tokenizer.from_file(str(Path(trimmed_dir) / "tokenizer" / "tokenizer.json"))
    unknown = small.token_to_id("<unk>")
    same = before = after = unknowns = 0
    for text in texts:
        a, b = (t.encode(text, add_special_tokens=False) for t in (full, small))
        same += a.tokens == b.tokens
        before, after = before + len(a.ids), after + len(b.ids)
        unknowns += b.ids.count(unknown) - a.ids.count(unknown)
    return {"texts": len(texts), "identical": same, "identical_share": round(same / len(texts), 4),
            "tokens_before": before, "tokens_after": after, "token_growth": round(after / before - 1, 4),
            "new_unknown_tokens": unknowns}


def measure(model, rows_path, threads=4):
    """Raw answers, load time, peak memory and seconds per clause on the CPU.

    A clause is its type question plus one rule's three questions, asked the way
    the server does: one batch per call. Run each model in its own process, or the
    peak memory belongs to whichever model was bigger.
    """
    import time

    import onnxruntime
    import psutil

    from .predict import INPUTS, build_items, collate_items, encode, read_rows
    from transformers import AutoTokenizer

    path = checkpoint_dir(model)
    cfg = json.loads((path / "rl_agent_config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(path / "tokenizer")
    rows = read_rows(rows_path)
    calls = [[(item["row"]["id"], item["qid"], item["k"], encode(tok, item, cfg)) for item in build_items(tok, [row], cfg)]
             for row in rows]
    process = psutil.Process()
    idle = process.memory_info()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    started = time.perf_counter()
    session = onnxruntime.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
    load = time.perf_counter() - started
    answers, seconds = [], {"clause_type": [], "rule": []}
    for row, call in zip(rows, calls):
        batch = collate_items([[entry[3] for entry in call]], tok.pad_token_id)
        feeds = {name: batch[name].numpy() for name in INPUTS}
        started = time.perf_counter()
        logits, _ = session.run(["logits", "act_logits"], feeds)
        seconds["clause_type" if row["task"] == "clause_type" else "rule"].append(time.perf_counter() - started)
        answers += [{"id": i, "question": q, "logits": logits[n][:k].astype(float).tolist()}
                    for n, (i, q, k, _) in enumerate(call)]
    memory = process.memory_info()
    peak = getattr(memory, "peak_wset", memory.rss)
    median = {name: float(np.median(values)) if values else 0.0 for name, values in seconds.items()}
    return {
        "model": str(path), "threads": threads, "load_seconds": round(load, 2),
        "model_peak_mb": round((peak - idle.rss) / 2**20), "process_peak_mb": round(peak / 2**20),
        # Memory the process owns. Weights the system maps from disk are not in it.
        "model_private_mb": round((getattr(memory, "private", 0) - getattr(idle, "private", 0)) / 2**20),
        "seconds_per_call": {name: round(value, 4) for name, value in median.items()},
        "seconds_per_clause": round(sum(median.values()), 4), "answers": answers,
    }


def compare_answers(before, after):
    """Largest logit difference and changed answers between two `measure` results."""
    other = {(a["id"], a["question"]): a["logits"] for a in after["answers"]}
    gaps, changed, by_question = [], [], Counter()
    for a in before["answers"]:
        x, y = np.asarray(a["logits"]), np.asarray(other[a["id"], a["question"]])
        gaps.append(float(np.abs(x - y).max()))
        if x.argmax() != y.argmax():
            changed.append((a["id"], a["question"]))
            by_question[a["question"]] += 1
    return {"answers": len(gaps), "max_logit_difference": round(max(gaps), 4),
            "median_logit_difference": round(float(np.median(gaps)), 4), "changed": len(changed),
            "changed_by_question": dict(by_question), "changed_rows": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("vocab", help="drop tokens these languages do not need")
    p.add_argument("checkpoint", help="`base`, a run name or a checkpoint folder")
    p.add_argument("out")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p = commands.add_parser("quantise", help="store an exported model in 8 or 4 bits")
    p.add_argument("onnx_dir")
    p.add_argument("out")
    p.add_argument("--bits", type=int, choices=(4, 8), default=8)
    p.add_argument("--method", choices=("auto", "nbits", "dynamic"), default="auto")
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--accuracy-level", type=int, choices=(1, 4), default=1,
                   help="1 keeps float32 activations (server/on-device parity); 4 uses dynamic int8 activations")
    p.add_argument("--single-file", action="store_true", help="for the browser; the runner needs two files")
    p = commands.add_parser("measure", help="answers, speed and memory of one ONNX folder")
    p.add_argument("model")
    p.add_argument("--rows", default=str(BUILD / "data" / "eval" / "val.jsonl"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--against", help="an earlier result to compare the answers with")
    p.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.command == "vocab":
        result = trim(args.checkpoint, args.out, args.size)
    elif args.command == "quantise":
        result = quantise(args.onnx_dir, args.out, args.bits, args.method, args.block_size, args.single_file,
                          args.accuracy_level)
    else:
        if "test" in Path(args.rows).stem:
            raise SystemExit("the test split is read by `python -m cgtrain.evaluate --final` only")
        result = measure(args.model, args.rows, args.threads)
        if args.against:
            result["compared"] = compare_answers(json.loads(Path(args.against).read_text(encoding="utf-8")), result)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result) + "\n", encoding="utf-8")
        result = {k: v for k, v in result.items() if k != "answers"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
