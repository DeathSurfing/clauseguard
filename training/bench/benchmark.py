"""Time the same 40-clause contract on two runner builds.

`before` is the runner that asks every rule about every clause (main at
799fd97); `after` finds the clause type first. Runs alternate, so other load on
the machine affects both alike, and one small request warms each session first.

    python training/bench/benchmark.py --model-dir models/multilingual \\
        --before OLD/clauseguard-runner --before-playbook OLD/indic_legal.yaml \\
        --after NEW/clauseguard-runner --runs 5 --out result.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from contract40 import CLAUSES, build_docx
from runner import PLAYBOOK, Client, runner

RULE_ROWS = 3  # decision, risk and review are three model rows in one call
TYPE_ROWS = 1


def analyze(client: Client, docx: bytes) -> dict:
    """One analysis through the job API, as the web client runs it."""
    started = time.perf_counter()
    job = client.upload("/v1/analyze/jobs", docx)["job_id"]
    last_total = 0
    while True:
        view = client.get(f"/v1/analyze/jobs/{job}")
        last_total = view["progress"]["total"] or last_total
        if view["status"] != "running":
            break
        time.sleep(0.05)
    seconds = time.perf_counter() - started
    if view["status"] != "succeeded":
        raise SystemExit(f"analysis {view['status']}: {view['error']}")

    clauses = view["result"]["clauses"]
    if len(clauses) != len(CLAUSES):
        raise SystemExit(f"expected {len(CLAUSES)} clauses, the runner found {len(clauses)}")
    findings = [finding for clause in clauses for finding in clause["findings"]]
    typed = [clause["clause_type"] for clause in clauses if clause.get("clause_type")]
    # One finding is one rule call. The job's own total must say the same, except
    # that it stays an estimate when no rule ran.
    calls = len(findings) + len(typed)
    if findings and last_total != calls:
        raise SystemExit(f"the job announced {last_total} model calls, the result shows {calls}")
    return {
        "seconds": round(seconds, 3),
        "model_calls": calls,
        "type_calls": len(typed),
        "rule_calls": len(findings),
        "model_rows": len(findings) * RULE_ROWS + len(typed) * TYPE_ROWS,
        "decisions": dict(sorted(Counter(f["decision"] for f in findings).items())),
        "statuses": dict(sorted(Counter(t["status"] for t in typed).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--before-playbook", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--after-playbook", type=Path, default=PLAYBOOK)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    docx = build_docx()
    results: dict[str, list[dict]] = {"before": [], "after": []}
    with (
        runner(args.before, args.model_dir, args.before_playbook, args.device, args.threads) as before,
        runner(args.after, args.model_dir, args.after_playbook, args.device, args.threads) as after,
    ):
        clients = {"before": before, "after": after}
        for client in clients.values():
            client.post_json("/v1/audit", {"clauses": [CLAUSES[0].text], "language": "en"})
        for run in range(args.runs):
            # Swap the order each time, so neither build always goes first.
            order = ("before", "after") if run % 2 == 0 else ("after", "before")
            for name in order:
                result = analyze(clients[name], docx)
                results[name].append(result)
                print(f"run {run + 1} {name:6} {result['seconds']:8.2f}s  "
                      f"{result['model_calls']} calls, {result['model_rows']} rows  "
                      f"{result['decisions']} {result['statuses']}", flush=True)

    summary = {
        name: {
            "median_seconds": statistics.median(r["seconds"] for r in runs),
            "min_seconds": min(r["seconds"] for r in runs),
            "max_seconds": max(r["seconds"] for r in runs),
            "model_calls": runs[0]["model_calls"],
            "model_rows": runs[0]["model_rows"],
        }
        for name, runs in results.items()
    }
    b, a = summary["before"], summary["after"]
    print(f"\n{'':8}{'median':>10}{'min':>10}{'max':>10}{'calls':>8}{'rows':>8}")
    for name, row in summary.items():
        print(f"{name:8}{row['median_seconds']:>9.2f}s{row['min_seconds']:>9.2f}s"
              f"{row['max_seconds']:>9.2f}s{row['model_calls']:>8}{row['model_rows']:>8}")
    print(f"after/before: time {a['median_seconds'] / b['median_seconds']:.3f}, "
          f"calls {a['model_calls'] / b['model_calls']:.3f}, rows {a['model_rows'] / b['model_rows']:.3f}")
    if args.out:
        args.out.write_text(json.dumps({
            "model_dir": str(args.model_dir), "device": args.device, "threads": args.threads,
            "clauses": len(CLAUSES), "summary": summary, "runs": results,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
