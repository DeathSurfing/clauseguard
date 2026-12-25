"""Ask a checkpoint every question in a JSONL file.

Every model, looped or not, PyTorch or ONNX, goes through this one path, so a
comparison between two of them is a comparison of the weights.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .laya_src import checkpoint_dir, use_laya

use_laya()

from laya.common import build_sequence, collate_items  # noqa: E402
from laya.train import encode_state, make_item, target_from_expected, target_from_gold, to_internal  # noqa: E402


def read_rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


FINAL_SPLITS = ("test", "heldout_synthetic", "external_type_test")


def refuse_final(path):
    """The final splits are opened by `cgtrain.evaluate --final` and nothing else."""
    if Path(path).stem in FINAL_SPLITS:
        raise SystemExit(f"{path} is a final split; it is read by `python -m cgtrain.evaluate --final` only")


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_items(tok, rows, cfg):
    """One Laya training item per labelled question, each tagged with its row.

    A question Laya cannot represent (options cut off by the head budget, an
    unknown label) stops the run instead of silently shrinking the data.
    """
    items = []
    for row in rows:
        state_ids = encode_state(tok, row["state"], cfg["max_len"])
        for qid, question in row["questions"].items():
            q = to_internal(qid, question)
            expected, gold = row.get("expected") or {}, row.get("gold") or {}
            labelled = qid in expected or qid in gold
            if qid in expected:
                target = target_from_expected(q, expected[qid])
            elif qid in gold:
                target = target_from_gold(q, gold[qid])
            else:
                size = 2 if q["t"] == "noul" else len(q["crit"])
                target = [1.0 / size] * size
            item, reason = make_item(tok, q, target, state_ids, cfg["head_max_len"], cfg["max_len"])
            if item is None:
                raise ValueError(f"row {row.get('id')}, question {qid}: {reason}")
            item.update(row=row, qid=qid, labelled=labelled)
            items.append(item)
    return items


def option_names(q):
    if q["t"] == "noul":
        return ["false", "true"]
    return [str(key) for key in (q["crit"].keys() if isinstance(q["crit"], dict) else q["crit"])]


def encode(tok, item, cfg):
    ids, markers = build_sequence(tok, None, item["q"], cfg["max_len"], cfg["head_max_len"],
                                  state_ids=item["state_ids"])[:2]
    return {"ids": ids, "markers": markers, "qtype": item["qtype"], "target": item["target"]}


def run_items(forward, tok, items, cfg, batch_size=16):
    """`forward(batch) -> (logits, act_logits)` over every item, in item order."""
    encoded = [encode(tok, item, cfg) for item in items]
    out = [None] * len(items)
    # Similar lengths share a batch, which wastes less padding.
    order = sorted(range(len(items)), key=lambda i: len(encoded[i]["ids"]))
    for start in range(0, len(order), batch_size):
        chosen = order[start:start + batch_size]
        batch = collate_items([[encoded[i] for i in chosen]], tok.pad_token_id)
        logits, act = forward(batch)
        for row, i in enumerate(chosen):
            out[i] = (np.asarray(logits[row][: items[i]["k"]], dtype=np.float64),
                      np.asarray(act[row], dtype=np.float64))
    return out


INPUTS = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")


def torch_forward(model, device):
    import torch

    def forward(batch):
        training = model.training
        model.eval()
        with torch.no_grad():
            logits, act = model(*(batch[name].to(device) for name in INPUTS))
        model.train(training)
        return logits.float().cpu().numpy(), act.float().cpu().numpy()

    return forward


def onnx_forward(model_dir):
    import onnxruntime

    session = onnxruntime.InferenceSession(str(Path(model_dir) / "model.onnx"),
                                           providers=["CPUExecutionProvider"])

    def forward(batch):
        return session.run(["logits", "act_logits"], {name: batch[name].numpy() for name in INPUTS})

    return forward


def load(name, device="auto", loops=None):
    """`(forward, tokenizer, config)` for a checkpoint or an exported ONNX folder."""
    from laya.train import resolve_device

    path = checkpoint_dir(name)
    if (path / "model.onnx").is_file():
        from transformers import AutoTokenizer

        cfg = json.loads((path / "rl_agent_config.json").read_text(encoding="utf-8"))
        return onnx_forward(path), AutoTokenizer.from_pretrained(path / "tokenizer"), cfg

    from .looped import load_any

    model, tok, cfg = load_any(path, loops=loops)
    device = resolve_device(device)
    return torch_forward(model.to(device).eval(), device), tok, cfg


def temperature_for(cfg, qtype, k):
    """The temperature ClauseGuard applies: the option-count bucket, else the type."""
    from laya.common import clamp_temperature, temp_bucket

    by_options = cfg.get("temperature_by_options") or {}
    raw = by_options.get(temp_bucket(qtype, k), (cfg.get("temperature") or [1.0] * 3)[qtype])
    return clamp_temperature(raw)


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def records(items, outputs):
    """JSON-ready raw answers. Probabilities are left to the reader, because they
    depend on the temperatures."""
    rows = []
    for item, (logits, act) in zip(items, outputs):
        names = option_names(item["q"])
        row = item["row"]
        rows.append({
            "id": row.get("id"), "question": item["qid"], "qtype": item["qtype"], "options": names,
            "logits": [round(float(v), 6) for v in logits],
            "act_logits": [round(float(v), 6) for v in act],
            "target": item["target"] if item["labelled"] else None,
            # A two-topic clause has no single right answer.
            "gold": names[int(np.argmax(item["target"]))] if item["labelled"] and max(item["target"]) > 0.99 else None,
            "clause_types": row.get("clause_types") or [row.get("clause_type")],
            **{key: row.get(key) for key in ("source", "split", "template", "task", "rule", "clause_type",
                                             "language", "needs_lawyer_review")},
            "state": row["state"],
        })
    return rows


def predict_rows(name, rows, device="auto", loops=None, batch_size=16):
    forward, tok, cfg = load(name, device, loops)
    items = build_items(tok, rows, cfg)
    return records(items, run_items(forward, tok, items, cfg, batch_size)), cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="`base`, a run name, a checkpoint folder or an ONNX folder")
    parser.add_argument("rows", help="JSONL file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--loops", type=int, help="override the loop count of a looped checkpoint")
    args = parser.parse_args()
    refuse_final(args.rows)
    answers, _ = predict_rows(args.model, read_rows(args.rows), args.device, args.loops)
    write_rows(args.out, answers)
    print(f"{len(answers)} answers -> {args.out}")


if __name__ == "__main__":
    main()
