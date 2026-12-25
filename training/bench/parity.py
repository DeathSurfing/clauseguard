"""Check that the server path and the on-device path return the same review.

Python ONNX Runtime stands in for the browser worker: like the worker, it runs
the prepared batch one row at a time and sends back raw logits. Both paths load
the same checkpoint, so only rounding may differ.

    python training/bench/parity.py --runner NEW/clauseguard-runner \\
        --model-dir models/multilingual

`--browser-model` runs a different export on the browser side, such as the fp16
file that production serves. Exits 1 if anything other than a number differs, or
if a number differs by more than --tolerance.
"""

from __future__ import annotations

import argparse
import base64
import json
import uuid
from pathlib import Path

import numpy as np
import onnxruntime as ort

from contract40 import build_docx
from runner import PLAYBOOK, runner


def tensor(value: str, dtype, *shape: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype=dtype).reshape(shape)


def answer(session: ort.InferenceSession, stage: dict) -> dict:
    """Do the worker's job for one stage."""
    batch, logits, act = stage["batch"], [], []
    if batch:
        rows, length, markers = batch["count"], batch["sequence_length"], batch["marker_count"]
        feeds = {
            "input_ids": tensor(batch["input_ids"], "<i8", rows, length),
            "attention_mask": tensor(batch["attention_mask"], "<i8", rows, length),
            "marker_pos": tensor(batch["marker_pos"], "<i8", rows, markers),
            "marker_mask": tensor(batch["marker_mask"], np.bool_, rows, markers),
            "qtype": tensor(batch["qtype"], "<i8", rows),
        }
        for row in range(rows):
            one = {name: value[row : row + 1] for name, value in feeds.items()}
            row_logits, row_act = session.run(["logits", "act_logits"], one)
            logits.append(row_logits)
            act.append(row_act)
    flat = lambda parts: np.concatenate(parts).ravel().astype(float).tolist() if parts else []
    return {"batch_id": stage["batch_id"], "logits": flat(logits), "act_logits": flat(act)}


def is_random_id(value) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def compare(server, device, path: str, numbers: list, others: list) -> None:
    if isinstance(server, dict) and isinstance(device, dict):
        for key in sorted(server.keys() | device.keys()):
            if path == "document" and key == "model":
                continue
            compare(server.get(key), device.get(key), f"{path}.{key}".lstrip("."), numbers, others)
    elif isinstance(server, list) and isinstance(device, list) and len(server) == len(device):
        for index, (left, right) in enumerate(zip(server, device)):
            compare(left, right, f"{path}[{index}]", numbers, others)
    elif isinstance(server, bool) or isinstance(device, bool):
        if server != device:
            others.append((path, server, device))
    elif isinstance(server, (int, float)) and isinstance(device, (int, float)):
        numbers.append((abs(server - device), path, server, device))
    elif server != device and not (is_random_id(server) and is_random_id(device)):
        others.append((path, server, device))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--browser-model", type=Path, help="model.onnx for the browser side")
    parser.add_argument("--playbook", type=Path, default=PLAYBOOK)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--tolerance", type=float, default=0.001)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    options = ort.SessionOptions()
    if args.threads:
        options.intra_op_num_threads = args.threads
    model = args.browser_model or args.model_dir / "model.onnx"
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    docx = build_docx()
    with runner(args.runner, args.model_dir, args.playbook, "cpu", args.threads) as client:
        server = client.upload("/v1/analyze", docx)
        stage = client.upload("/v1/analyze/local/prepare", docx)
        rows = [stage["batch"]["count"]]
        stage = client.post_json("/v1/analyze/local/route", answer(session, stage))
        rows.append(stage["batch"]["count"] if stage["batch"] else 0)
        device = client.post_json("/v1/analyze/local/complete", answer(session, stage))

    numbers: list = []
    others: list = []
    compare(server, device, "", numbers, others)
    largest = max(numbers, default=(0.0, "", 0, 0))
    findings = sum(len(clause["findings"]) for clause in server["clauses"])
    print(f"{len(server['clauses'])} clauses, {findings} findings; browser rows: {rows[0]} type, {rows[1]} rule")
    where = f" at {largest[1]} ({largest[2]} vs {largest[3]})" if largest[0] else ""
    print(f"numbers compared: {len(numbers)}, differing: {sum(n[0] > 0 for n in numbers)}, "
          f"largest difference {largest[0]:.6g}{where}")
    print(f"other differences (decision, risk, review, type, status, text): {len(others)}")
    for path, left, right in others[:50]:
        print(f"  {path}: server {str(left)[:80]!r}, on-device {str(right)[:80]!r}")
    if args.out:
        args.out.write_text(json.dumps({
            "clauses": len(server["clauses"]), "findings": findings, "rows": rows,
            "largest_difference": largest[0], "largest_at": largest[1],
            "other_differences": [{"path": p, "server": l, "on_device": r} for p, l, r in others],
        }, indent=2) + "\n", encoding="utf-8")
    return 1 if others or largest[0] > args.tolerance else 0


if __name__ == "__main__":
    raise SystemExit(main())
