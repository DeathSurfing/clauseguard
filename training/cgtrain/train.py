"""Fine-tune the multilingual Laya checkpoint on ClauseGuard's data.

    python -m cgtrain.train --arm core

This runs Laya's own training loop (`laya.train.train_model`) with its
documented settings. `laya.train.finetune` wraps the same loop, but it cannot
pick an epoch on a separate validation file and it takes its calibration slice
out of the training rows, so this module replaces the wrapper and nothing else.
Every setting that differs from Laya's default is written to `run.json`.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict, fields
from importlib import metadata
from pathlib import Path

from .laya_src import BASE_REPO, BASE_REVISION, BASE_SUBFOLDER, BUILD, LAYA_COMMIT, TRAINING, checkpoint_dir, use_laya
from .predict import build_items, read_rows, records, run_items, torch_forward

use_laya()

import torch  # noqa: E402
from laya.train import (  # noqa: E402
    TrainConfig,
    load_checkpoint,
    optimizer_updates,
    prior_collapse_message,
    resolve_device,
    save_checkpoint,
    train_model,
)

from .calibrate import calibrate, macro_loss  # noqa: E402

# Laya's published run spends 352 optimizer updates. Its docs report that small
# datasets collapse to the class prior when they get far fewer.
REFERENCE_UPDATES = 352


def plan_grad_accum(n_items, epochs, micro_batch=8, target=REFERENCE_UPDATES):
    """The largest accumulation (at most Laya's 8) that still reaches `target` updates.

    Epochs stay as asked; a smaller effective batch is how a small dataset gets
    enough updates.
    """
    for grad_accum in (8, 4, 2):
        if optimizer_updates(n_items, micro_batch, grad_accum, epochs) >= target:
            return grad_accum
    return 1


def deviations(config):
    default = TrainConfig()
    return {f.name: {"laya_default": getattr(default, f.name), "used": getattr(config, f.name)}
            for f in fields(TrainConfig) if getattr(default, f.name) != getattr(config, f.name)}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(device):
    names = ("torch", "transformers", "tokenizers", "safetensors", "numpy")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=TRAINING, capture_output=True, text=True)
    return {
        "python": platform.python_version(), "packages": {name: metadata.version(name) for name in names},
        "laya_commit": LAYA_COMMIT, "base": f"{BASE_REPO}/{BASE_SUBFOLDER}@{BASE_REVISION}",
        "clauseguard_commit": commit.stdout.strip() or None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    }


def data_files(arm):
    folder = Path(arm) if Path(arm).is_dir() else BUILD / "data" / arm
    return folder / "train.jsonl", folder / "val.jsonl"


def collapse(answers):
    """Laya's own warning when predictions no longer depend on the input."""
    rows = []
    for a in answers:
        rows.append((a["qtype"], a["logits"], a["target"], len(a["target"])))
    return prior_collapse_message(rows)


def train_once(train_rows, val_rows, out_dir, config, device):
    """One seed. Keeps the epoch with the lowest validation loss."""
    model, tok, cfg = load_checkpoint(str(checkpoint_dir("base")))
    items = build_items(tok, train_rows, cfg)
    val_items = build_items(tok, val_rows, cfg)
    forward = torch_forward(model, device)
    curve = []

    def score(epoch, train_loss):
        answers = records(val_items, run_items(forward, tok, val_items, cfg))
        loss, groups = macro_loss(answers)
        entry = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": loss, "val_loss_by_group": groups,
                 "collapsed": collapse(answers)}
        curve.append(entry)
        print(f"epoch {epoch + 1}: validation loss {loss:.4f}", flush=True)
        if epoch >= 0 and loss <= min(e["val_loss"] for e in curve if e["epoch"] > 0):
            save_checkpoint(model, tok, dict(cfg, fine_tuned=True, temperature=[1.0] * 3), str(out_dir))
            from .export import clean_tokenizer

            clean_tokenizer(out_dir)

    model.to(device)
    score(-1, None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    train_model(model, tok, items, config, device, cfg["max_len"], cfg["head_max_len"], on_epoch_end=score)
    seconds = time.perf_counter() - started
    best = min(curve[1:], key=lambda e: e["val_loss"])
    return {
        "seed": config.seed, "curve": curve, "best_epoch": best["epoch"], "collapsed": best["collapsed"],
        "train_items": len(items), "val_items": len(val_items), "seconds": round(seconds, 1),
        "items_per_second": round(len(items) * config.epochs / seconds, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, help="data arm under build/data, or a folder")
    parser.add_argument("--name", help="run name (default: the arm)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=("rlcd", "soft-ce"), default="rlcd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2, help="extra seeds to try when a run collapses")
    parser.add_argument("--grad-accum", type=int, help="default: chosen from the number of rows")
    parser.add_argument("--limit", type=int, help="use only the first N training rows (smoke runs)")
    args = parser.parse_args()

    train_path, val_path = data_files(args.arm)
    train_rows, val_rows = read_rows(train_path), read_rows(val_path)
    if wrong := [r["id"] for r in train_rows if r.get("split") != "train"] + \
            [r["id"] for r in val_rows if r.get("split") != "val"]:
        raise SystemExit(f"rows from another split: {wrong[:5]}")
    train_rows = train_rows[:args.limit]
    out_dir = BUILD / "runs" / (args.name or Path(args.arm).name)
    device = resolve_device("auto")

    questions = sum(len(row["questions"]) for row in train_rows)
    grad_accum = args.grad_accum or plan_grad_accum(questions, args.epochs)
    attempts = []
    for seed in range(args.seed, args.seed + args.retries + 1):
        config = TrainConfig(epochs=args.epochs, encoder_lr=args.encoder_lr, head_lr=args.head_lr,
                             loss=args.loss, grad_accum=grad_accum, seed=seed)
        updates = optimizer_updates(questions, config.micro_batch, grad_accum, args.epochs)
        print(f"seed {seed}: {questions} questions, {updates} updates", flush=True)
        attempts.append(train_once(train_rows, val_rows, out_dir, config, device))
        if not attempts[-1]["collapsed"]:
            break
        print("this seed collapsed:", attempts[-1]["collapsed"], flush=True)

    run = {
        "kind": "standard", "name": out_dir.name, "arm": str(args.arm), "config": asdict(config),
        "differs_from_laya_defaults": deviations(config),
        "differs_from_laya_finetune": [
            "the epoch is chosen on the validation file instead of keeping the last one",
            "no calibration slice is taken out of the training rows; temperatures are fitted on validation",
        ],
        "updates": updates, "reference_updates": REFERENCE_UPDATES,
        "data": {str(p.name): {"sha256": file_hash(p), "rows": len(r)}
                 for p, r in ((train_path, train_rows), (val_path, val_rows))},
        "environment": environment(device), "attempts": attempts,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    if math.isnan(attempts[-1]["curve"][-1]["val_loss"]):
        raise SystemExit("validation loss is NaN")
    calibration = calibrate(out_dir, val_path)
    print(json.dumps({"run": str(out_dir), "best_epoch": attempts[-1]["best_epoch"],
                      "seconds": attempts[-1]["seconds"], "peak_vram_gb": attempts[-1]["peak_vram_gb"],
                      "routing": calibration["routing"]}, indent=2))


if __name__ == "__main__":
    main()
