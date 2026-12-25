"""Depth distillation: a looped Laya's deeper loops teach its shallower ones.

    python -m cgtrain.depth --run RUN --teacher RUN --arm ARM --rounds 2

This is the last training stage of DoRy 2.0 (NVIDIA, 2026), for a model that picks
from fixed options instead of writing text. DoRy samples an answer from the model at
k loops and uses

    delta = log p(answer | k + 1 loops) - log p(answer | k loops)

as the reward of a policy gradient. Averaged over every option instead of a sample,
that gradient is exactly the gradient of KL(p_k || p_{k+1}). Laya's options are
listed in the question, so the average costs nothing and has no sampling noise.

As in DoRy, the deepest loop count is a frozen copy and the others teach with their
current weights. A round first lets the deepest loop learn from the labels and the
standard Laya, because it has nothing to pass down until it is better than the
shallow ones. DoRy gets that from its earlier stages. The next round freezes the
new model.

`run.json` keeps the gap between the loop counts before and after. Without a gap
at the start, this stage cannot help.
"""

import argparse
import copy
import json
import math
import random
import time

from .laya_src import BUILD, checkpoint_dir, use_laya
from .looped import (
    MASKED,
    Answers,
    cross_kl,
    length_batches,
    load_any,
    pick_loops,
    split_holdout,
    teacher_agreement,
)
from .predict import INPUTS, build_items, encode, read_rows, records, run_items, torch_forward

use_laya()

import torch  # noqa: E402
from laya import common  # noqa: E402
from laya.train import resolve_device, save_checkpoint, soft_ce_loss  # noqa: E402


def depth_loss(deeper_logits, logits, mask):
    """KL(ours || deeper): DoRy's advantage, averaged over every option."""
    deeper = deeper_logits.detach().masked_fill(~mask, MASKED).log_softmax(-1)
    ours = logits.masked_fill(~mask, MASKED).log_softmax(-1)
    return (ours.exp() * (ours - deeper) * mask).sum(-1).mean()


def deeper_answer(student, frozen, inputs, loops, max_loops):
    """The answer with one loop more: the frozen copy's at full depth, else ours."""
    with torch.no_grad():
        model = frozen if loops + 1 == max_loops else student
        return model(inputs, loops + 1)[0]


def deepest_loss(student, teacher, inputs, batch, max_loops, args):
    """Full depth learns from the labels and from the standard Laya."""
    mask, labelled = batch["marker_mask"], batch["labelled"]
    logits, _ = student(inputs, max_loops)
    with torch.no_grad():
        target, _ = teacher(inputs)
    loss = args.teacher_weight * cross_kl(target, logits, mask, args.temperature)
    if labelled.any():
        loss = loss + args.label_weight * soft_ce_loss(logits[labelled], batch["target"][labelled], mask[labelled])
    return loss


def gaps(by_loops):
    """How much better the deepest loop count is than one loop. Positive is better."""
    first, last = by_loops[min(by_loops)], by_loops[max(by_loops)]
    out = {"val_loss": round(first["val_loss"] - last["val_loss"], 4)}
    if "teacher_agreement" in first:
        out["teacher_kl"] = round(first["teacher_agreement"]["mean_kl"] - last["teacher_agreement"]["mean_kl"], 4)
    return out


def main():
    from .calibrate import calibrate, macro_loss, validation_summary
    from .train import data_files, environment, file_hash

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="the looped run to start from")
    parser.add_argument("--teacher", required=True, help="the standard run it was distilled from")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--name", help="run name (default: RUN-depth)")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--deep-epochs", type=int, default=1, help="epochs per round for the deepest loop")
    parser.add_argument("--depth-epochs", type=int, default=1, help="epochs per round of depth distillation")
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=2e-5)
    parser.add_argument("--loop-lr", type=float, default=5e-4)
    parser.add_argument("--label-weight", type=float, default=1.0)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--anchor-weight", type=float, default=0.5,
                        help="keeps full depth near its frozen copy while the shallower loops learn")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--holdout", type=float, default=0.05, help="must match the run being continued")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only the first N labelled and N transfer rows (smoke runs)")
    args = parser.parse_args()

    device = resolve_device("auto")
    model, tok, cfg = load_any(checkpoint_dir(args.run))
    if cfg.get("loop", {}).get("max_loops", 1) < 2:
        raise SystemExit(f"{args.run} has no extra loops to learn from")
    max_loops = cfg["loop"]["max_loops"]
    standard, _, standard_cfg = load_any(checkpoint_dir(args.teacher))
    if "loop" in standard_cfg or standard_cfg.get("compress"):
        raise SystemExit("the teacher must be a standard checkpoint")
    cfg.update(temperature=[1.0] * 3, temperature_by_options={})

    train_path, val_path = data_files(args.arm)
    transfer_path = BUILD / "data" / "distill" / "transfer.jsonl"
    unlabelled, held = split_holdout(
        [{**row, "expected": {}, "gold": {}} for row in read_rows(transfer_path)], args.holdout)
    rows = read_rows(train_path)[:args.limit] + unlabelled[:args.limit]
    if wrong := [r["id"] for r in rows if r.get("split") not in ("train", "transfer")]:
        raise SystemExit(f"rows from another split: {wrong[:5]}")
    val_rows = read_rows(val_path)
    items, val_items = build_items(tok, rows, cfg), build_items(tok, val_rows, cfg)
    held_items = build_items(tok, held[:args.limit], cfg)
    encoded = [encode(tok, item, cfg) for item in items]
    lengths = [len(row["ids"]) for row in encoded]

    model.to(device)
    standard.to(device).eval().requires_grad_(False)
    student, teacher = Answers(model), Answers(standard)
    held_answers = run_items(torch_forward(standard, device), tok, held_items, cfg)
    out_dir = BUILD / "runs" / (args.name or f"{checkpoint_dir(args.run).name}-depth")

    def measure(network, full):
        """Validation loss at every loop count, and with `full` the rest as well."""
        forward, found = torch_forward(network, device), {}
        for k in range(1, max_loops + 1):
            network.encoder.loop["loops"] = k
            answers = records(val_items, run_items(forward, tok, val_items, cfg))
            found[k] = {"val_loss": macro_loss(answers)[0]}
            if full:
                found[k].update(validation_summary(answers), teacher_agreement=teacher_agreement(
                    held_items, run_items(forward, tok, held_items, cfg), held_answers))
        return found

    def average(by_loops):
        return sum(entry["val_loss"] for entry in by_loops.values()) / len(by_loops)

    groups = {"encoder": [], "head": [], "looping": []}
    for name, parameter in model.named_parameters():
        kind = "looping" if ".looping." in name else "encoder" if name.startswith("encoder.") else "head"
        groups[kind].append(parameter)
    rates = {"encoder": args.encoder_lr, "head": args.head_lr, "looping": args.loop_lr}
    generator = torch.Generator().manual_seed(args.seed)
    stages = [(r, stage, epoch) for r in range(1, args.rounds + 1)
              for stage, epochs in (("deepest", args.deep_epochs), ("depth", args.depth_epochs))
              for epoch in range(epochs)]
    per_epoch = math.ceil(len(items) / args.micro_batch)

    before = measure(model, True)
    history, best, frozen, optimizer, scheduler = [], math.inf, None, None, None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for number, (round_number, stage, epoch) in enumerate(stages):
        if epoch == 0:
            # Every stage has its own optimiser and schedule: the goals differ.
            optimizer = torch.optim.AdamW([{"params": groups[k], "lr": rates[k]} for k in groups],
                                          weight_decay=0.01, fused=device.type == "cuda")
            epochs = args.deep_epochs if stage == "deepest" else args.depth_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=per_epoch * epochs, eta_min=1e-6)
            if stage == "depth":
                # Without the hook that keeps the student's encoder output.
                duplicate = copy.deepcopy(model).eval().requires_grad_(False)
                duplicate.encoder._forward_hooks.clear()
                frozen = Answers(duplicate)
        model.train()
        total = torch.zeros((), device=device)
        for chosen in length_batches(lengths, args.micro_batch, random.Random(args.seed + number)):
            batch = common.collate_items([[encoded[i] for i in chosen]], tok.pad_token_id)
            batch = {name: batch[name].to(device) for name in (*INPUTS, "target")}
            batch["labelled"] = torch.tensor([items[i]["labelled"] for i in chosen], device=device)
            inputs, mask = [batch[name] for name in INPUTS], batch["marker_mask"]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                if stage == "deepest":
                    loss = deepest_loss(student, teacher, inputs, batch, max_loops, args)
                else:
                    loops = int(torch.randint(1, max_loops, (1,), generator=generator))
                    target = deeper_answer(student, frozen, inputs, loops, max_loops)
                    loss = depth_loss(target, student(inputs, loops)[0], mask)
                    # A quarter of the rows is enough to stop full depth drifting.
                    part = slice(0, max(1, len(chosen) // 4))
                    few = [value[part] for value in inputs]
                    with torch.no_grad():
                        fixed, _ = frozen(few, max_loops)
                    loss = loss + args.anchor_weight * cross_kl(fixed, student(few, max_loops)[0], mask[part])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.detach()
        model.eval()
        found = measure(model, True)
        entry = {"round": round_number, "stage": stage, "epoch": epoch + 1,
                 "train_loss": float(total) / per_epoch, "gap": gaps(found), "by_loops": found}
        history.append(entry)
        print(f"round {round_number} {stage}: loss {entry['train_loss']:.4f}, validation",
              {k: round(v["val_loss"], 4) for k, v in found.items()}, "gap", entry["gap"], flush=True)
        if math.isnan(average(found)):
            raise SystemExit("validation loss is NaN")
        # Only a finished round counts: the deepest stage alone leaves the rest behind.
        if stage == "depth" and average(found) <= best:
            best = average(found)
            save_checkpoint(model, tok, cfg, str(out_dir))
            from .export import clean_tokenizer

            clean_tokenizer(out_dir)
            kept = entry
    seconds = time.perf_counter() - started
    peak = round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None

    # Score the saved half-precision weights, which are what gets exported.
    saved_model, _, saved = load_any(out_dir)
    after = measure(saved_model.to(device).eval(), True)
    saved["loop"]["loops"] = pick_loops(after)
    (out_dir / "rl_agent_config.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    run = {
        "kind": "looped", "name": out_dir.name, "from": args.run, "teacher": args.teacher, "arm": args.arm,
        "config": vars(args), "loop": saved["loop"], "kept_round": kept["round"],
        "before": before, "gap_before": gaps(before), "by_loops": after, "gap_after": gaps(after),
        "improved_on_validation": average(after) < average(before), "history": history,
        "differs_from_dory": [
            "the policy gradient is averaged over all options instead of sampled",
            "a round first trains the deepest loop on labels and the standard Laya",
            "full depth is held near its frozen copy while the shallower loops learn",
        ],
        "data": {path.name: file_hash(path) for path in (train_path, transfer_path, val_path)},
        "environment": environment(device), "seconds": round(seconds, 1), "peak_vram_gb": peak,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    calibrate(out_dir, val_path)
    print(json.dumps({key: run[key] for key in ("name", "kept_round", "gap_before", "gap_after",
                                                "improved_on_validation", "seconds", "peak_vram_gb")}, indent=2))


if __name__ == "__main__":
    main()
