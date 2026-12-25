"""Count redlines on ordinary clauses: `python training/bench/redlines.py small-plain-s0 ...`.

Asks each model the matching rule's decision on 20 single-topic clauses of the
synthetic 40-clause contract: ten that read as ordinary and ten that read as a
problem. The split is the author's reading. No lawyer has checked it.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from contract40 import CLAUSES  # noqa: E402

from cgtrain import playbook  # noqa: E402
from cgtrain.predict import predict_rows  # noqa: E402

RULES = {
    "payment": "payment", "liability": "liability_cap", "indemnity": "indemnity", "termination": "termination",
    "data_protection": "data_protection", "intellectual_property": "ip_ownership",
    "dispute_resolution": "dispute_resolution", "work_restraint": "employment_noncompete",
}
STARTS = {
    "ordinary": (
        "Any undisputed amount that remains", "Except for fraud", "Neither party is liable",
        "Supplier shall indemnify Customer against third", "Either party may terminate this Agreement by thirty",
        "Supplier shall process personal data only", "On learning of unauthorised", "On full payment",
        "Any dispute arising", "While the engagement continues",
    ),
    "problem": (
        "Customer may deduct", "Supplier shall be liable without", "Supplier shall indemnify and hold",
        "Customer may terminate this Agreement at any", "This Agreement renews", "Supplier may collect",
        "Everything that Supplier", "Disputes shall be decided", "This Agreement is governed", "For three years after",
    ),
}


def rows():
    pb = playbook.load()
    found = []
    for kind, starts in STARTS.items():
        for start in starts:
            (clause,) = [c for c in CLAUSES if len(c.types) == 1 and c.text.startswith(start)]
            rule = RULES[clause.types[0]]
            found.append({
                "id": f"{kind}/{len(found)}", "source": "contract40", "split": "bench", "template": start,
                "task": "rule", "rule": rule, "clause_type": clause.types[0], "clause_types": list(clause.types),
                "language": "en", "state": playbook.render_prompt(pb, rule, clause.text, "en"),
                "questions": playbook.rule_questions(pb), "expected": {}, "gold": {},
            })
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="run names, checkpoint folders or ONNX folders")
    args = parser.parse_args()
    asked = rows()
    for name in args.models:
        counts = Counter()
        for answer in predict_rows(name, asked)[0]:
            if answer["question"] == "decision":
                best = max(range(len(answer["options"])), key=answer["logits"].__getitem__)
                counts[answer["id"].split("/")[0], answer["options"][best]] += 1
        parts = [f"{kind}: " + ", ".join(f"{d} {counts[kind, d]}" for d in ("accept", "redline", "escalate"))
                 for kind in STARTS]
        print(f"{name}  " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
