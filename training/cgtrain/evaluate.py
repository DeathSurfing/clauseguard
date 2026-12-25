"""Compare checkpoints on the same rows and write a report.

    python -m cgtrain.evaluate --models base core core-looped
    python -m cgtrain.evaluate --models base core core-looped --final

A model is a run, a checkpoint folder or an exported ONNX folder. `core-looped@2`
means that checkpoint at two loops. Every model gets temperatures and thresholds
fitted on validation for exactly its own weights.

Without `--final` only the validation split is read. `--final` reads the test split,
the held-out synthetic templates and the outside clause-type test, and records that
it did, so they are scored once, after every choice has been made. Every answer is
kept in `<report>-answers.jsonl`, so a later question needs no second read.
"""

import argparse
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import metrics, playbook
from .calibrate import calibrate, calibration_file, probabilities
from .laya_src import BUILD, checkpoint_dir
from .predict import FINAL_SPLITS, predict_rows, read_rows, softmax

EVAL = BUILD / "data" / "eval"
READ_LOG = "final_reads.jsonl"


def claim_final(eval_dir, reports_dir, models, reason=None):
    """Record the one final read. A second read needs a stated reason, which is kept."""
    log = Path(reports_dir) / READ_LOG
    if log.exists() and not reason:
        raise SystemExit(f"the test split was already read (see {log}). Reading it again to choose "
                         "between models would make its numbers meaningless; pass --reread REASON to record why.")
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "models": models, "reason": reason or "final evaluation",
             "sha256": {name: hashlib.sha256((Path(eval_dir) / f"{name}.jsonl").read_bytes()).hexdigest()
                        for name in FINAL_SPLITS if (Path(eval_dir) / f"{name}.jsonl").exists()}}
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return entry


def parse(spec):
    """`run@k` is a looped run at k loops."""
    name, _, loops = spec.partition("@")
    return name, int(loops) if loops else None


def shipped_thresholds():
    types = playbook.load()["clause_types"]
    return types["run_threshold"], types["min_confidence"]


def fingerprint(path, val_path):
    """Identifies the weights, the parts of the config that change the answers, and the
    validation rows. Copies made by the export tools can carry a calibration that was
    fitted for the model they were made from."""
    path, digest = Path(path), hashlib.sha256()
    weights = [f for f in (path / "model.onnx", path / "model.onnx.data") if f.is_file()]
    for file in [*(weights or [path / "model.safetensors"]), path / "tokenizer" / "tokenizer.json", Path(val_path)]:
        with open(file, "rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    cfg = json.loads((path / "rl_agent_config.json").read_text(encoding="utf-8"))
    cfg = {key: value for key, value in cfg.items() if not key.startswith("temperature")}
    digest.update(json.dumps(cfg, sort_keys=True).encode())
    return digest.hexdigest()


def settings(spec, val_path, device):
    """The model's temperatures and its tuned thresholds. They are fitted on validation
    unless that was already done for exactly these weights."""
    name, loops = parse(spec)
    path = checkpoint_dir(name)
    if loops and (path / "model.onnx").is_file():
        raise SystemExit(f"{spec}: an ONNX export has one fixed loop count; leave out @{loops}")
    file, wanted = calibration_file(name, loops), fingerprint(path, val_path)
    fitted = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    if fitted.get("fitted_for") != wanted:
        fitted = {**calibrate(name, val_path, device, loops), "fitted_for": wanted}
        file.write_text(json.dumps(fitted, indent=2) + "\n", encoding="utf-8")
    pairs = {"shipped": shipped_thresholds()}
    if fitted.get("routing"):
        pairs["tuned"] = (fitted["routing"]["run_threshold"], fitted["routing"]["min_confidence"])
    return fitted, pairs


def add_answers(answers, fitted, pairs):
    """One flat record per labelled question, with the calibrated answer. `pairs` names
    the threshold pairs to route with. The clause itself is left out."""
    out = []
    for a in answers:
        if a["target"] is None:
            continue
        p = probabilities(a, fitted)
        raw = softmax(a["logits"])
        predicted = a["options"][int(np.argmax(a["logits"]))]
        entry = {**{k: a[k] for k in ("id", "question", "source", "template", "language", "rule", "clause_type",
                                      "clause_types", "options", "logits", "target", "gold")},
                 "needs_lawyer_review": bool(a["needs_lawyer_review"]), "probabilities": p, "predicted": predicted,
                 "confidence": max(p.values()), "raw_confidence": float(raw.max()), "correct": predicted == a["gold"],
                 "cluster": f"{a['source']}:{a['template'] or a['id']}"}
        if a["question"] == "clause_type":
            entry["routes"] = {}
            for pair, thresholds in pairs.items():
                status, matched = metrics.route(p, *thresholds)
                entry["routes"][pair] = {"status": status, "matched": matched,
                                         "outcome": metrics.routing_outcome(a["clause_types"], status, matched)}
            if a["gold"] is None:
                entry["question"] = "two_topics"
        out.append(entry)
    return out


def end_to_end(entries):
    """One record per rule label: the clause's own type answer joined to its rule answer.
    Both rows of a clause share an id up to the last colon."""
    def clause(entry):
        return entry["id"].rsplit(":", 1)[0]

    types = {clause(e): e for e in entries if "routes" in e}
    answers = {(e["id"], e["question"]): e for e in entries}
    out = []
    for rule in (e for e in entries if e["question"] == "decision"):
        typed, review = types.get(clause(rule)), answers.get((rule["id"], "review"))
        wants_review = review is not None and review["predicted"] == "true"
        routes = None if typed is None else {
            pair: {"outcome": metrics.end_to_end(route["status"], route["matched"], rule["clause_type"], rule["gold"],
                                                 rule["predicted"], wants_review),
                   "other_rules_ran": bool(set(route["matched"]) - {rule["clause_type"]})}
            for pair, route in typed["routes"].items()}
        out.append({"id": rule["id"], "cluster": rule["cluster"], "gold": rule["gold"], "routes": routes})
    return out


def end_to_end_metrics(entries):
    """Shares are of all clauses with a rule label, the unscored ones included."""
    joined = end_to_end(entries)
    scored = [e for e in joined if e["routes"]]
    if not joined:
        return None
    out = {"clauses": len(scored), "without_a_type_answer": len(joined) - len(scored), "pairs": {}}
    for pair in scored[0]["routes"] if scored else ():
        found = Counter(e["routes"][pair]["outcome"] for e in scored)
        problems = [e for e in scored if e["gold"] != "accept"]
        silent = sum(e["routes"][pair]["outcome"] in ("silent_accept", "silent_miss") for e in problems)
        out["pairs"][pair] = {
            **{name: metrics.rate(found[name], len(scored)) for name in metrics.END_TO_END},
            "problems_nobody_was_told_about": metrics.rate(silent, len(problems)),
            "scored_beside_other_rules": sum(e["routes"][pair]["other_rules_ran"] and
                                             e["routes"][pair]["outcome"] != "unscored" for e in scored),
            "unscored_ids": [e["id"] for e in scored if e["routes"][pair]["outcome"] == "unscored"]}
    return out


def with_ci(value, statistic, entries):
    interval = metrics.bootstrap(statistic, [e["cluster"] for e in entries])
    return {"value": value, **interval}


def type_metrics(entries):
    if not entries:
        return None
    gold = [e["gold"] for e in entries]
    predicted = [e["predicted"] for e in entries]
    f1, per_label = metrics.macro_f1(gold, predicted)

    def f1_of(index):
        return metrics.macro_f1([gold[i] for i in index], [predicted[i] for i in index])[0]

    correct = np.array([e["correct"] for e in entries], float)
    return {
        "rows": len(entries), "accuracy": metrics.rate(correct.sum(), len(entries)),
        "accuracy_by_template": with_ci(float(correct.mean()), lambda i: float(correct[i].mean()), entries),
        "macro_f1": with_ci(f1, f1_of, entries), "per_type": per_label,
        "largest_class_share": max(Counter(gold).values()) / len(gold),
        "routing": {pair: {name: metrics.rate(sum(e["routes"][pair]["outcome"] == name for e in entries), len(entries))
                           for name in metrics.ROUTING_OUTCOMES} for pair in entries[0]["routes"]},
        "calibration_error": metrics.calibration_error([e["confidence"] for e in entries], correct),
        "calibration_error_uncalibrated": metrics.calibration_error([e["raw_confidence"] for e in entries], correct),
    }


def two_topic_metrics(entries):
    """Clauses about two topics: did both rules run? A flagged clause is counted as
    flagged, whichever rules ran beside the flag."""
    if not entries:
        return None

    def result(entry, route):
        if route["status"] == "uncertain":
            return "flagged"
        wanted = [t for t in entry["clause_types"] if t != "other"]
        ran = sum(t in route["matched"] for t in wanted)
        return "all_ran" if ran == len(wanted) else "some_ran" if ran else "none_ran"

    out = {"rows": len(entries), "templates": len({e["cluster"] for e in entries}), "routing": {}}
    for pair in entries[0]["routes"]:
        found = Counter(result(e, e["routes"][pair]) for e in entries)
        out["routing"][pair] = {name: metrics.rate(found[name], len(entries))
                                for name in ("all_ran", "some_ran", "none_ran", "flagged")}
    return out


def decision_metrics(entries, reviews):
    """`reviews` maps a row id to the model's answer to the review question."""
    if not entries:
        return None
    gold = [e["gold"] for e in entries]
    predicted = [e["predicted"] for e in entries]
    problems = [e for e in entries if e["gold"] != "accept"]
    accepted = [e for e in problems if e["predicted"] == "accept"]
    not_redline = [e for e in entries if e["gold"] != "redline"]
    correct = np.array([e["correct"] for e in entries], float)
    f1, _ = metrics.macro_f1(gold, predicted)
    return {
        "rows": len(entries), "accuracy": metrics.rate(correct.sum(), len(entries)),
        "accuracy_by_template": with_ci(float(correct.mean()), lambda i: float(correct[i].mean()), entries),
        "macro_f1": f1, "confusion": metrics.confusion(gold, predicted, metrics.DECISIONS),
        "largest_class_share": max(Counter(gold).values()) / len(gold),
        "problem_clauses_accepted": metrics.rate(len(accepted), len(problems)),
        "problem_clauses_accepted_without_review_flag": metrics.rate(
            sum(reviews.get(e["id"]) != "true" for e in accepted), len(problems)),
        "false_redlines": metrics.rate(sum(e["predicted"] == "redline" for e in not_redline), len(not_redline)),
        "calibration_error": metrics.calibration_error([e["confidence"] for e in entries], correct),
        "calibration_error_uncalibrated": metrics.calibration_error([e["raw_confidence"] for e in entries], correct),
    }


def summarise(entries):
    def of(question):
        return [e for e in entries if e["question"] == question]

    reviews = {e["id"]: e["predicted"] for e in of("review")}
    return {
        "clause_type": type_metrics(of("clause_type")),
        "two_topics": two_topic_metrics(of("two_topics")),
        "decision": decision_metrics(of("decision"), reviews),
        "end_to_end": end_to_end_metrics(entries),
        "risk": metrics.rate(sum(e["correct"] for e in of("risk")), len(of("risk"))),
        "review": metrics.rate(sum(e["correct"] for e in of("review")), len(of("review"))),
    }


def differences(entries, reference):
    """Paired accuracy change on the same rows, resampled by template."""
    out = {}
    before = {(e["id"], e["question"]): e for e in reference}
    for question in ("clause_type", "decision"):
        mine = [e for e in entries if e["question"] == question]
        if not mine:
            continue
        change = np.array([float(e["correct"]) - float(before[e["id"], question]["correct"]) for e in mine])
        out[question] = {**with_ci(float(change.mean()), lambda i: float(change[i].mean()), mine),
                         "better": int((change > 0).sum()), "worse": int((change < 0).sum())}
    return out


def breakdown(entries, key):
    return {str(value): summarise([e for e in entries if e[key] == value])
            for value in sorted({e[key] for e in entries}, key=str)}


def evaluate(models, splits, eval_dir, device="auto", answers_path=None):
    """Every model answers the same rows. The first model is the reference. Answers are
    written as soon as a model has given them, so a later failure cannot lose them."""
    val_path = Path(eval_dir) / "val.jsonl"
    report = {"models": {}, "splits": {}}
    entries = {}
    data = {split: read_rows(Path(eval_dir) / f"{split}.jsonl") for split in splits}
    for name in models:
        fitted, pairs = settings(name, val_path, device)
        report["models"][name] = {"temperature": fitted["temperature"],
                                  "temperature_by_options": fitted["temperature_by_options"],
                                  "thresholds": {pair: {"run_threshold": run, "min_confidence": least}
                                                 for pair, (run, least) in pairs.items()}}
        for split, rows in data.items():
            run, loops = parse(name)
            answers, _ = predict_rows(run, rows, device, loops)
            entries[split, name] = add_answers(answers, fitted, pairs)
            if answers_path is not None:
                with open(answers_path, "a", encoding="utf-8", newline="\n") as handle:
                    for entry in entries[split, name]:
                        handle.write(json.dumps({"model": name, "split": split, **entry}, ensure_ascii=False) + "\n")
    for split, rows in data.items():
        report["splits"][split] = {
            "rows": len(rows), "templates": len({(r["source"], r.get("template") or r["id"]) for r in rows}),
            "models": {name: {**summarise(entries[split, name]),
                              "by_source": breakdown(entries[split, name], "source"),
                              "by_needs_lawyer_review": breakdown(entries[split, name], "needs_lawyer_review"),
                              "change_from_" + models[0]: differences(entries[split, name], entries[split, models[0]])}
                       for name in models}}
    return report, entries


def percent(entry):
    if entry is None or entry.get("rate") is None:
        return "no rows"
    return f"{entry['count']}/{entry['total']} = {entry['rate']:.0%} ({entry['low']:.0%} to {entry['high']:.0%})"


def number(entry, digits=2):
    if entry is None:
        return "n/a"
    if not isinstance(entry, dict):
        return f"{entry:.{digits}f}"
    if entry["value"] is None:
        return "n/a"
    if entry["low"] is None:
        return f"{entry['value']:.{digits}f} (one template, no interval)"
    return f"{entry['value']:.{digits}f} ({entry['low']:.{digits}f} to {entry['high']:.{digits}f})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def markdown(report):
    lines = ["# Evaluation", "",
             "Every model answers the same rows. Ranges are 95% intervals. Rates use Wilson intervals, which treat "
             "rows as independent; many rows share a template, so the intervals marked *by template*, which resample "
             "whole templates, are the honest ones.", "",
             "Synthetic clauses are not real contracts. These numbers do not show that a model is ready for one.", ""]
    def shown(pair):
        return f"{pair['run_threshold']} / {pair['min_confidence']}" if pair else "none"

    lines += table(["Model", "Temperatures (choice, score, noul)", "By option count",
                    "Shipped thresholds (run / confidence)", "Tuned on validation"],
                   [[name, m["temperature"], m["temperature_by_options"], shown(m["thresholds"]["shipped"]),
                     shown(m["thresholds"].get("tuned"))] for name, m in report["models"].items()])
    pairs = [p for p in ("shipped", "tuned") if any(p in m["thresholds"] for m in report["models"].values())]
    for split, data in report["splits"].items():
        models = data["models"]
        names = list(models)
        lines += ["", f"## {split}", "", f"{data['rows']} rows from {data['templates']} templates.", ""]

        def rows_for(task, wanted):
            return [[label] + [render(models[n][task]) for n in names] for label, render in wanted]

        def by_pair(task, group, wanted):
            """One row per outcome and threshold pair, the pairs next to each other."""
            return table(["", "thresholds", *names], [
                [label, pair, *(percent(models[n][task][group].get(pair, {}).get(key)) for n in names)]
                for key, label in wanted for pair in pairs])

        if models[names[0]]["clause_type"]:
            lines += ["### Clause type", ""] + table(["", *names], rows_for("clause_type", [
                ("Accuracy", lambda m: percent(m["accuracy"])),
                ("Accuracy, by template", lambda m: number(m["accuracy_by_template"])),
                ("Macro F1, by template", lambda m: number(m["macro_f1"])),
                ("Always guessing the largest class", lambda m: f"{m['largest_class_share']:.0%}"),
                ("Calibration error", lambda m: number(m["calibration_error"], 3)),
                ("Calibration error before calibration", lambda m: number(m["calibration_error_uncalibrated"], 3)),
            ])) + [""]
            lines += by_pair("clause_type", "routing", (
                ("right", "Exactly the right rule, or correctly not covered"), ("extra_rule", "An extra rule ran"),
                ("flagged", "Flagged for a lawyer"), ("missed", "Right rule skipped, nobody told"))) + [""]
            per_type = models[names[0]]["clause_type"]["per_type"]
            lines += table(["F1 per type", "rows", *names], [
                [t, per_type[t]["support"], *(f"{models[n]['clause_type']['per_type'][t]['f1']:.2f}" for n in names)]
                for t in per_type]) + [""]
        if models[names[0]]["two_topics"]:
            lines += ["### Clauses about two topics", "",
                      f"{models[names[0]]['two_topics']['rows']} clauses, not counted above.", ""]
            lines += by_pair("two_topics", "routing", (
                ("all_ran", "Both rules ran"), ("some_ran", "Exactly one ran, nobody told"),
                ("none_ran", "Neither ran, nobody told"), ("flagged", "Flagged for a lawyer"))) + [""]
        if models[names[0]]["decision"]:
            lines += ["### Decision", ""] + table(["", *names], rows_for("decision", [
                ("Accuracy", lambda m: percent(m["accuracy"])),
                ("Accuracy, by template", lambda m: number(m["accuracy_by_template"])),
                ("Macro F1", lambda m: number(m["macro_f1"])),
                ("Always guessing the largest class", lambda m: f"{m['largest_class_share']:.0%}"),
                ("Problem clauses wrongly accepted", lambda m: percent(m["problem_clauses_accepted"])),
                ("... and not flagged for review either",
                 lambda m: percent(m["problem_clauses_accepted_without_review_flag"])),
                ("False redlines", lambda m: percent(m["false_redlines"])),
                ("Calibration error", lambda m: number(m["calibration_error"], 3)),
                ("Calibration error before calibration", lambda m: number(m["calibration_error_uncalibrated"], 3)),
            ])) + [""]
            for name in names:
                matrix = models[name]["decision"]["confusion"]
                lines += table([f"{name}: true \\ predicted", *metrics.DECISIONS],
                               [[g, *(matrix[g][p] for p in metrics.DECISIONS)] for g in metrics.DECISIONS]) + [""]
        whole = models[names[0]]["end_to_end"]
        if whole and whole["pairs"]:
            lines += ["### Both steps together", "",
                      f"{whole['clauses']} clauses with a rule label, from finding the type to the rule's answer. A "
                      "clause is flagged when its type is uncertain, the rule says escalate or the review answer is yes. "
                      "A right decision counts as right even when it is flagged too.", ""]
            if whole["without_a_type_answer"]:
                lines += [f"{whole['without_a_type_answer']} more have no clause-type row and are left out.", ""]
            lines += by_pair("end_to_end", "pairs", (
                ("right", "Right decision"), ("flagged", "Not the right decision, but a lawyer is asked"),
                ("silent_accept", "Problem accepted, nobody told"),
                ("silent_miss", "Problem not covered by any rule that ran, nobody told"),
                ("wrong_redline", "Redlined wrongly, no flag"),
                ("not_checked", "Acceptable clause, no rule ran"),
                ("unscored", "Cannot be scored: only rules for other types ran"),
                ("problems_nobody_was_told_about", "**Of the problem clauses: nobody was told**"))) + [""]
            lines += ["Clauses that cannot be scored went to the wrong rule only. The model was never asked that rule, "
                      "so its answer is unknown, and there is no label to compare it with. They are not counted as "
                      "silent problems, so that share is a lower bound. Where another rule ran beside the right one, only the "
                      "right rule's answer is scored.", ""]
            unscored = [[n, pair, ", ".join(found["unscored_ids"])] for n in names
                        for pair, found in models[n]["end_to_end"]["pairs"].items() if found["unscored_ids"]]
            if unscored:
                lines += table(["Not scored", "thresholds", "rows"], unscored) + [""]
        elif whole:
            lines += ["No clause with a rule label has a clause-type row, so the two steps cannot be scored together.",
                      ""]
        lines += table(["Other questions", *names], [
            ["Risk level correct", *(percent(models[n]["risk"]) for n in names)],
            ["Review answer correct", *(percent(models[n]["review"]) for n in names)]]) + [""]
        key = "change_from_" + names[0]
        changes = [[n, q, f"{d['value']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f})" if d["low"] is not None
                    else f"{d['value']:+.2f}", d["better"], d["worse"]]
                   for n in names[1:] for q, d in models[n][key].items()]
        if changes:
            lines += table([f"Accuracy change from {names[0]}", "question", "by template", "rows fixed", "rows broken"],
                           changes) + [""]
        for title, group in (("By source", "by_source"), ("By needs_lawyer_review", "by_needs_lawyer_review")):
            body = []
            for value in models[names[0]][group]:
                for n in names:
                    part = models[n][group][value]
                    kind, decision = part["clause_type"], part["decision"]
                    body.append([value, n, percent(kind and kind["accuracy"]),
                                 percent(decision and decision["accuracy"]),
                                 percent(decision and decision["problem_clauses_accepted"]),
                                 percent(decision and decision["false_redlines"])])
            lines += table([title, "model", "type accuracy", "decision accuracy", "problems accepted",
                            "false redlines"], body) + [""]
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True,
                        help="`base`, run names, checkpoint folders or ONNX folders; the first is the reference")
    parser.add_argument("--final", action="store_true", help="read the test split, once, at the end")
    parser.add_argument("--reread", metavar="REASON", help="read the test split again and record why")
    parser.add_argument("--eval-dir", default=str(EVAL))
    parser.add_argument("--out", default=str(BUILD / "reports"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Fit every model on validation before the test split is opened.
    for name in args.models:
        settings(name, Path(args.eval_dir) / "val.jsonl", args.device)
    if args.final:
        claim_final(args.eval_dir, out, args.models, args.reread)
        splits = [s for s in FINAL_SPLITS if (Path(args.eval_dir) / f"{s}.jsonl").exists()]
    else:
        splits = ["val"]
    stem, answers = "validation", out / "validation-answers.jsonl"
    if args.final:
        # A second read never replaces the answers of the first.
        reads = len((out / READ_LOG).read_text(encoding="utf-8").splitlines())
        stem = "final" if reads == 1 else f"final-{reads}"
        answers = out / f"{stem}-answers.jsonl"
    answers.write_text("", encoding="utf-8")
    report, _ = evaluate(args.models, splits, args.eval_dir, args.device, answers)
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = markdown(report)
    (out / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
