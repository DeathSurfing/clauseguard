"""Fit temperatures and routing thresholds on the validation split.

Writes the temperatures into the checkpoint's `rl_agent_config.json`, which is
where ClauseGuard reads them, and everything else into `calibration.json`. The
thresholds belong to the playbook, so this only proposes them.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics
from .laya_src import BUILD, checkpoint_dir, use_laya
from .predict import build_items, load, read_rows, records, refuse_final, run_items, softmax, temperature_for

use_laya()

from laya.calibrate import fit_one_temperature  # noqa: E402
from laya.common import QTYPE_NAMES, temp_bucket  # noqa: E402

# Laya wants 2,000 rows before it fits an option-count bucket. The validation
# split is far smaller, yet the clause-type question (9 options) and the decision
# (3 options) need different temperatures, so the floor is lowered on purpose.
MIN_ROWS = 20

# What each routing outcome costs. A clause nobody is told about is much worse
# than a needless flag. This is a product judgement, not something the data says.
COST = {"right": 0.0, "extra_rule": 1.0, "flagged": 1.0, "missed": 10.0}
SHIPPED = (0.25, 0.6)


def fit_temperatures(answers):
    """`(temperature, temperature_by_options, rows per bucket)` from labelled answers."""
    by_type, by_bucket = defaultdict(list), defaultdict(list)
    for answer in answers:
        if answer["target"] is None:
            continue
        k = len(answer["options"])
        pair = (np.asarray(answer["logits"], dtype=np.float32), np.asarray(answer["target"], dtype=np.float32))
        by_type[answer["qtype"]].append(pair)
        by_bucket[temp_bucket(answer["qtype"], k)].append(pair)
    temperature = [round(fit_one_temperature(by_type[t], min_n=MIN_ROWS), 4) for t in sorted(QTYPE_NAMES)]
    buckets = {name: round(fit_one_temperature(pairs, min_n=MIN_ROWS), 4)
               for name, pairs in sorted(by_bucket.items()) if len(pairs) >= MIN_ROWS}
    return temperature, buckets, {name: len(pairs) for name, pairs in sorted(by_bucket.items())}


def probabilities(answer, cfg):
    """Calibrated probabilities, rounded as ClauseGuard rounds them."""
    k = len(answer["options"])
    p = softmax(np.asarray(answer["logits"]) / temperature_for(cfg, answer["qtype"], k))
    return {name: round(float(v), 4) for name, v in zip(answer["options"], p)}


def routing_costs(typed, run_threshold, min_confidence):
    """Mean cost, with every group counting the same, and the outcome counts. A group
    is a data source, and its two-topic clauses are a group of their own."""
    per_source, counts = defaultdict(list), dict.fromkeys(metrics.ROUTING_OUTCOMES, 0)
    for source, types, p in typed:
        outcome = metrics.routing_outcome(types, *metrics.route(p, run_threshold, min_confidence))
        counts[outcome] += 1
        per_source[source, len(types) > 1].append(COST[outcome])
    return float(np.mean([np.mean(costs) for costs in per_source.values()])), counts


def tune_thresholds(answers, cfg):
    """The cheapest pair on a coarse grid; ties go to the pair nearest the shipped one."""
    typed = [(a["source"], a["clause_types"], probabilities(a, cfg)) for a in answers
             if a["question"] == "clause_type" and a["target"] is not None]
    if not typed:
        return None
    best = None
    for run_threshold in np.arange(0.10, 0.51, 0.05):
        for min_confidence in np.arange(0.50, 0.96, 0.05):
            pair = (round(float(run_threshold), 2), round(float(min_confidence), 2))
            cost, counts = routing_costs(typed, *pair)
            distance = abs(pair[0] - SHIPPED[0]) + abs(pair[1] - SHIPPED[1])
            key = (round(cost, 6), distance)
            if best is None or key < best[0]:
                best = (key, pair, counts)
    cost, counts = routing_costs(typed, *SHIPPED)
    return {
        "run_threshold": best[1][0], "min_confidence": best[1][1],
        "cost": best[0][0], "outcomes": best[2], "rows": len(typed), "cost_table": COST,
        "with_shipped": {"run_threshold": SHIPPED[0], "min_confidence": SHIPPED[1],
                         "cost": cost, "outcomes": counts},
    }


def macro_loss(answers, fit=True):
    """Cross-entropy averaged over (question, source) groups, so a large outside
    dataset cannot decide which epoch is best. Lower is better."""
    cfg = {}
    if fit:
        temperature, buckets, _ = fit_temperatures(answers)
        cfg = {"temperature": temperature, "temperature_by_options": buckets}
    groups = defaultdict(list)
    for a in answers:
        if a["target"] is None:
            continue
        p = softmax(np.asarray(a["logits"]) / temperature_for(cfg, a["qtype"], len(a["options"])))
        groups[a["question"], a["source"]].append(-float(np.dot(a["target"], np.log(np.maximum(p, 1e-9)))))
    per_group = {f"{q} / {s}": round(float(np.mean(v)), 4) for (q, s), v in sorted(groups.items(), key=str)}
    return float(np.mean(list(per_group.values()))), per_group


def validation_summary(answers):
    """Plain accuracy per question, for comparing layouts and loop counts."""
    hits = defaultdict(list)
    for a in answers:
        if a["gold"] is not None:
            hits[a["question"]].append(a["options"][int(np.argmax(a["logits"]))] == a["gold"])
    return {"correct": {q: f"{sum(h)}/{len(h)}" for q, h in sorted(hits.items())}}


def calibration_file(name, loops=None):
    """Where a model's calibration lives. The base sits in a shared download cache,
    so its file goes under build/runs."""
    folder = BUILD / "runs" / "base" if str(name) == "base" else checkpoint_dir(name)
    return folder / (f"calibration-k{loops}.json" if loops else "calibration.json")


def calibrate(name, val_path, device="auto", loops=None):
    """Calibrate one checkpoint, or one loop count of a looped checkpoint. A run's
    own config gets the temperatures; the base and a loop override never do."""
    path = checkpoint_dir(name)
    file = calibration_file(name, loops)
    forward, tok, cfg = load(name, device, loops)
    items = build_items(tok, read_rows(val_path), cfg)
    answers = records(items, run_items(forward, tok, items, cfg))
    temperature, buckets, rows = fit_temperatures(answers)
    cfg = dict(cfg, temperature=temperature, temperature_by_options=buckets)
    result = {
        "fitted_on": str(Path(val_path).name), "temperature": temperature,
        "temperature_by_options": buckets, "rows_per_bucket": rows, "min_rows": MIN_ROWS,
        "routing": tune_thresholds(answers, cfg),
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if str(name) != "base" and loops is None:
        (path / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--val", default=str(BUILD / "data" / "eval" / "val.jsonl"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--loops", type=int, help="calibrate this loop count of a looped checkpoint")
    args = parser.parse_args()
    refuse_final(args.val)
    print(json.dumps(calibrate(args.model, args.val, args.device, args.loops), indent=2))


if __name__ == "__main__":
    main()
