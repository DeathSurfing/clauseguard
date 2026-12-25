"""The questions and prompts the model is asked, built from the playbook.

This mirrors `crates/api/src/playbook.rs`. `training/fixtures/prompt_parity.json`
is written by the Rust service and checked from both sides, so training and
serving cannot use different text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
PLAYBOOK_PATH = REPO / "playbooks" / "indic_legal.yaml"

# These three live in playbook.rs, not in the YAML.
DECISION_QUESTION = (
    "Does the clause meet the playbook requirement, and can the pre-approved fallback fix it?"
)
RISK_QUESTION = "How much legal risk does this clause create for the Customer?"
REVIEW_QUESTION = (
    "Does this clause require review by an Indian-qualified lawyer before signature?"
)
CLAUSE_TYPE_ID = "clause_type"

Playbook = dict[str, Any]
Questions = dict[str, dict[str, Any]]


def load(path: str | Path | None = None) -> Playbook:
    return yaml.safe_load(Path(path or PLAYBOOK_PATH).read_text(encoding="utf-8"))


def rule(pb: Playbook, rule_id: str) -> dict[str, Any]:
    for item in pb["rules"]:
        if item["id"] == rule_id:
            return item
    raise KeyError(f"no rule {rule_id!r} in the playbook")


def type_questions(pb: Playbook) -> Questions:
    types = pb["clause_types"]
    return {
        CLAUSE_TYPE_ID: {
            "type": "choice",
            "instructions": types["question"],
            "criteria": {option["id"]: option["definition"] for option in types["options"]},
        }
    }


def rule_questions(pb: Playbook) -> Questions:
    contract = pb["output_contract"]
    decision = contract["decision"]
    return {
        "decision": {
            "type": "choice",
            "instructions": DECISION_QUESTION,
            "criteria": {label: decision["meaning"][label] for label in decision["labels"]},
        },
        "risk": {
            "type": "score",
            "instructions": RISK_QUESTION,
            "criteria": list(contract["risk"]["levels"]),
        },
        "review": {"type": "noul", "instructions": REVIEW_QUESTION},
    }


def render_type_prompt(pb: Playbook, clause: str, lang: str) -> str:
    # The clause goes in last, so placeholder-looking text in it stays as written.
    return (
        pb["clause_type_prompt_template"]
        .replace("{language_label}", pb["language_labels"][lang])
        .replace("{clause}", clause)
    )


def render_prompt(pb: Playbook, rule_id: str, clause: str, lang: str) -> str:
    requirement = rule(pb, rule_id)["requirement"]
    return (
        pb["prompt_template"]
        .replace("{rule_id}", rule_id)
        .replace("{requirement_en}", requirement["en"])
        .replace("{requirement_hi}", requirement["hi"])
        .replace("{language_label}", pb["language_labels"][lang])
        .replace("{clause}", clause)
    )
