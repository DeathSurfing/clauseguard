"""Export a run to the ONNX folder ClauseGuard loads as `MODEL_DIR`.

    python -m cgtrain.export core
    python -m cgtrain.export core-elastic --loops 2

Runs the pinned `laya-rust/tools/export_onnx.py` with `--verify`. A looped
checkpoint is exported unrolled: the graph repeats the shared layers, the
weights are stored once, and the inputs and outputs are the same, so the server
and the browser load it like any other Laya export.
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from . import looped
from .calibrate import calibrate, calibration_file
from .laya_src import BUILD, checkpoint_dir, laya_source
from .predict import build_items, load, onnx_forward, read_rows, refuse_final, run_items

# The exporter's own limits for PyTorch against ONNX Runtime.
LOGIT_TOLERANCE, ACT_TOLERANCE = 1e-3, 1e-2


def exporter():
    """The pinned export tool, building looped checkpoints as well."""
    path = laya_source() / "laya-rust" / "tools" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("laya_export_onnx", path)
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    tool.build_model = looped.build_model
    return tool


def clean_tokenizer(folder):
    """Strip any baked-in truncation or padding from `tokenizer.json`.

    Upstream Laya calls the fast tokenizer with `truncation=True, max_length=48`
    for option descriptions, which mutates the Rust tokenizer state before
    `save_pretrained()` writes `tokenizer.json`. Python ignores it on later
    calls, but `laya-rust` applies it to every prompt and silently truncates
    clauses.
    """
    path = Path(folder) / "tokenizer" / "tokenizer.json"
    if not path.is_file():
        return False
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("truncation") is None and spec.get("padding") is None:
        return False
    spec["truncation"] = None
    spec["padding"] = None
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    return True


def at_loops(name, loops):
    """A copy of a looped checkpoint whose config serves `loops` loops, with the
    temperatures fitted for that count. An export has one fixed loop count."""
    source = checkpoint_dir(name)
    file = calibration_file(name, loops)
    if not file.exists():
        calibrate(name, BUILD / "data" / "eval" / "val.jsonl", loops=loops)
    fitted = json.loads(file.read_text(encoding="utf-8"))
    cfg = json.loads((source / "rl_agent_config.json").read_text(encoding="utf-8"))
    cfg["loop"]["loops"] = loops
    cfg.update(temperature=fitted["temperature"], temperature_by_options=fitted["temperature_by_options"])
    # Not `export-source`: `compress.export` empties its folder of the same name there.
    target = BUILD / "export-loops" / f"{source.name}-k{loops}"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for folder in ("encoder", "tokenizer"):
        shutil.copytree(source / folder, target / folder)
    try:
        os.link(source / "model.safetensors", target / "model.safetensors")
    except OSError:
        shutil.copy2(source / "model.safetensors", target / "model.safetensors")
    (target / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    clean_tokenizer(target)
    return target


def compare(checkpoint, exported, rows):
    """Largest difference between PyTorch and ONNX on real prompts, on the CPU."""
    forward, tok, cfg = load(checkpoint, device="cpu")
    items = build_items(tok, rows, cfg)
    torch_out = run_items(forward, tok, items, cfg, batch_size=4)
    onnx_out = run_items(onnx_forward(exported), tok, items, cfg, batch_size=4)
    logits = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(torch_out, onnx_out))
    act = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(torch_out, onnx_out))
    same = sum(int(np.argmax(a[0]) == np.argmax(b[0])) for a, b in zip(torch_out, onnx_out))
    return {"questions": len(items), "max_logit_difference": logits, "max_act_difference": act,
            "same_answer": same, "passed": logits <= LOGIT_TOLERANCE and act <= ACT_TOLERANCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="`base` or a run name")
    parser.add_argument("--out", default=str(BUILD / "onnx"), help="parent folder of the export")
    parser.add_argument("--rows", default=str(BUILD / "data" / "eval" / "val.jsonl"),
                        help="prompts for the PyTorch / ONNX comparison")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--loops", type=int, help="fixed loop count (default: the one in the checkpoint)")
    args = parser.parse_args()
    refuse_final(args.rows)

    source = at_loops(args.model, args.loops) if args.loops else checkpoint_dir(args.model)
    if json.loads((source / "rl_agent_config.json").read_text(encoding="utf-8")).get("compress"):
        from . import compress

        # Stores the rounded weights as integers, which the pinned tool cannot.
        out_dir = compress.export(source, out_root=args.out)
    else:
        out_dir = Path(exporter().export_one(str(source), out_root=args.out, token=None, opset=18,
                                             do_verify=True, force=True))
    clean_tokenizer(out_dir)
    # Spread over the file, so every question kind and length is likely to appear.
    rows = read_rows(args.rows)
    rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    result = compare(source, out_dir, rows)
    result["bytes"] = sum(f.stat().st_size for f in out_dir.glob("model.onnx*"))
    (out_dir / "export.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_dir": str(out_dir), **result}, indent=2))
    if not result["passed"]:
        raise SystemExit("ONNX and PyTorch differ by more than the exporter allows")


if __name__ == "__main__":
    main()
