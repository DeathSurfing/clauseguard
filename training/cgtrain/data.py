"""Build the training and evaluation data: `python -m cgtrain.data`.

Downloads four public datasets at pinned revisions, maps them to the playbook's
clause types and rules, adds our synthetic clauses, and writes JSONL files plus a
manifest to `training/build/data/`. The same inputs always give the same bytes.

The output holds third-party contract text and is git-ignored. See
`training/DATA.md` for sources, licences and known gaps.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from . import playbook as P
from . import synthetic

TRAINING = P.REPO / "training"
OUT = TRAINING / "build" / "data"
SEED = 0

SOURCES = {
    "redline": {
        "repo": "DeathSurfing/indian-law-triage-redline",
        "revision": "8f9cf16a8f98b4842032d07e3f011f32067cac3c",
        "licence": "CC BY 4.0",
    },
    "cuad": {
        "repo": "dvgodoy/CUAD_v1_Contract_Understanding_clause_classification",
        "revision": "2647c92f634569acbdfbd694ad5488293c55b3f7",
        "licence": "CC BY 4.0",
        "attribution": "CUAD v1, The Atticus Project",
    },
    "alea": {
        "repo": "alea-institute/alea-clause-type",
        "revision": "59660584fe9a773b8071b94a926e8eaf95925525",
        "licence": "CC BY 4.0",
        "attribution": "ALEA Institute",
    },
    "ledgar": {
        "repo": "coastalcph/lex_glue",
        "revision": "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c",
        "licence": "UNCLEAR: the LexGLUE card says CC BY 4.0, the original LEDGAR release states no licence",
        "attribution": "LEDGAR (Tuggener et al., 2020) via LexGLUE (Chalkidis et al., 2022)",
    },
}
ARMS = {
    "core": [],
    "core_cuad": ["cuad"],
    "core_cuad_alea": ["cuad", "alea"],
    "core_cuad_alea_ledgar": ["cuad", "alea", "ledgar"],
}

# Rows per source and clause type. "other" gets twice as many: it is the widest
# class. Without a cap, 80,000 US provisions would drown the Indian clauses.
EXTERNAL_CAP = {"train": 60, "validation": 12, "test": 20}
# Clauses per source in the unlabelled transfer set. LEDGAR is left out because its
# licence is unclear. These CUAD labels mark names and dates, not clauses.
TRANSFER_CAP = {"cuad": 2_400, "alea": 2_400}
NOT_CLAUSES = {"Parties", "Document Name", "Agreement Date", "Effective Date", "Expiration Date"}
# Rows per dataset wording, so a wording repeated in many agreements does not
# outweigh the rest.
TEMPLATE_CAP = 8
# Two clauses sharing this much of the shorter one's word trigrams are near-copies.
NEAR_DUPLICATE = 0.6
LENGTH = (60, 1_800)

# Labels that hold a payment or IP clause only some of the time. The text has to
# mention the topic as the playbook defines it.
PAYMENT = r"invoice|overdue|past due|late payment|set[- ]?off|withhold(ing)? payment|within .{1,30} days"
OWNERSHIP = r"\b(own(s|ed|ership)?|vests?|assigns?|title|work[- ](made[- ])?for[- ]hire)\b"
EMPLOYEE = r"\b(employee|executive|consultant)\b"

# Source label -> (clause type, pattern the text must contain).
# "Change Of Control" is left out: many of those clauses are termination rights.
CUAD_LABELS = {
    "Cap On Liability": ("liability", None),
    "Uncapped Liability": ("liability", None),
    "Termination For Convenience": ("termination", None),
    "Renewal Term": ("termination", None),
    "Notice Period To Terminate Renewal": ("termination", None),
    "Revenue/Profit Sharing": ("payment", PAYMENT),
    "Minimum Commitment": ("payment", PAYMENT),
    "Price Restrictions": ("payment", PAYMENT),
    "Ip Ownership Assignment": ("intellectual_property", None),
    "Joint Ip Ownership": ("intellectual_property", None),
    "Governing Law": ("dispute_resolution", None),
    "Non-Compete": ("work_restraint", EMPLOYEE),
    "No-Solicit Of Employees": ("work_restraint", EMPLOYEE),
    "Anti-Assignment": ("other", None),
    "Audit Rights": ("other", None),
    "Insurance": ("other", None),
    "Warranty Duration": ("other", None),
    "Third Party Beneficiary": ("other", None),
}
ALEA_LABELS = {
    "limitation_of_liability": ("liability", None),
    "indemnification": ("indemnity", r"indemnif|hold harmless"),
    "termination": ("termination", r"terminat"),
    "setoff": ("payment", r"set[- ]?off|withhold"),
    "interest": ("payment", PAYMENT),
    "intellectual_property": ("intellectual_property", OWNERSHIP),
    "arbitration": ("dispute_resolution", None),
    "jurisdiction": ("dispute_resolution", None),
    "governing_law": ("dispute_resolution", None),
    "non_compete": ("work_restraint", EMPLOYEE),
    "non_solicit": ("work_restraint", EMPLOYEE),
    "severability": ("other", None),
    "entire_agreement": ("other", None),
    "notices": ("other", None),
    "assignment": ("other", None),
    "confidentiality": ("other", None),
    "amendments": ("other", None),
    "force_majeure": ("other", None),
    "insurance": ("other", None),
    "counterparts": ("other", None),
    "waiver": ("other", None),
}
LEDGAR_LABELS = {
    "Indemnifications": ("indemnity", r"indemnif|hold harmless"),
    "Indemnity": ("indemnity", r"indemnif|hold harmless"),
    "Terminations": ("termination", r"terminat"),
    "Payments": ("payment", PAYMENT),
    "Fees": ("payment", PAYMENT),
    "Intellectual Property": ("intellectual_property", OWNERSHIP),
    "Arbitration": ("dispute_resolution", None),
    "Governing Laws": ("dispute_resolution", None),
    "Jurisdictions": ("dispute_resolution", None),
    "Consent To Jurisdiction": ("dispute_resolution", None),
    "Submission To Jurisdiction": ("dispute_resolution", None),
    "Venues": ("dispute_resolution", None),
    "Severability": ("other", None),
    "Entire Agreements": ("other", None),
    "Notices": ("other", None),
    "Assignments": ("other", None),
    "Confidentiality": ("other", None),
    "Amendments": ("other", None),
    "Insurances": ("other", None),
    "Counterparts": ("other", None),
    "Headings": ("other", None),
}


@dataclass
class Clause:
    id: str
    source: str
    split: str
    template: str
    text: str
    # None only in the transfer set, for a source label we do not map.
    clause_type: str | None
    language: str = "en"
    rule: str | None = None
    decision: str | None = None
    needs_lawyer_review: bool = False
    # A second topic, for a clause that covers two.
    second_type: str | None = None
    grams: frozenset[str] = field(default_factory=frozenset, repr=False)

    @property
    def clause_types(self) -> list[str]:
        return [t for t in (self.clause_type, self.second_type) if t]


# --- text -------------------------------------------------------------------


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_notes(text: str) -> str:
    """Drop the dataset's bracketed notes. They describe the contract, not the
    clause, and would give the answer away."""
    return clean(re.sub(r"\[[^\]]*\]", " ", text))


def normal(text: str) -> str:
    text = re.sub(r"\d[\d,.]*", "#", text.lower())
    return re.sub(r"[^\w#]+", " ", text).strip()


def trigrams(text: str) -> frozenset[str]:
    words = normal(text).split()
    if len(words) < 3:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i : i + 3]) for i in range(len(words) - 2))


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def order_key(text: str) -> str:
    """A fixed pseudo-random order that does not depend on input order."""
    return hashlib.sha256(f"{SEED}:{text}".encode()).hexdigest()


# --- the redline dataset ----------------------------------------------------


def load_mapping(path: Path = TRAINING / "mapping.yaml") -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def label(mapping: dict, issue: str, template: str) -> dict:
    """The mapping for one wording of an issue."""
    entry = dict(mapping["issues"][issue])
    entry.update(entry.pop("templates", {}).get(template, {}))
    return entry


def registry_templates(source: str) -> list[tuple[str, str, str]]:
    """(issue, template name, wording) from the dataset's registry.py. The file is
    parsed, never executed."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "clause"):
            continue
        fields = {kw.arg: kw.value for kw in node.keywords}
        issue = ast.literal_eval(fields["id"])
        for index, wording in enumerate(ast.literal_eval(fields["templates"])):
            out.append((issue, f"t{index}", wording))
    return out


def pattern(wording: str) -> re.Pattern[str]:
    parts = re.split(r"(\{[^}]*\})", wording)
    return re.compile(
        "".join(".+?" if part.startswith("{") else re.escape(part) for part in parts), re.S
    )


def redline_clauses(rows: dict[str, list[dict]], registry: str, mapping: dict, stats: Counter):
    template_split: dict[str, str] = {}
    out: list[Clause] = []

    def add(row_id, source, split, issue, template, text):
        entry = label(mapping, issue, template)
        name = template if template.startswith("rl-pair") else f"{issue}.{template}"
        out.append(
            Clause(
                id=row_id,
                source=source,
                split=split,
                template=name,
                text=strip_notes(text),
                clause_type=entry["clause_type"],
                rule=entry["rule"] if entry["decision"] else None,
                decision=entry["decision"],
                needs_lawyer_review=entry["needs_lawyer_review"],
            )
        )

    for split, items in rows.items():
        for row in items:
            if row["task"] != "clause_review":
                continue
            template = row["template_id"].split(".")[-1]
            text = re.search(r'Clause: "(.*)"\s*$', row["input"], re.S)[1]
            if not row["pair_id"]:
                if template_split.setdefault(row["template_id"], split) != split:
                    raise ValueError(f"{row['template_id']} is in two dataset splits")
            add(row["id"], "redline_clause", split, row["issue"], template, text)

    patterns = [(i, t, pattern(w)) for i, t, w in registry_templates(registry)]
    for split, items in rows.items():
        for row in items:
            if row["task"] != "contract_review":
                continue
            clauses = re.finditer(r"(?ms)^\d+\. (.*?)(?=\n\n\d+\. |\Z)", row["input"])
            for number, match in enumerate(clauses, 1):
                text = match[1].strip()
                hit = next(((i, t) for i, t, p in patterns if p.fullmatch(text)), None)
                if hit is None:
                    raise ValueError(f"{row['id']} clause {number} matches no wording")
                # Agreements in one split reuse wordings from another split.
                if template_split.get(".".join(hit)) != split:
                    stats[f"agreement clause skipped, wording not in {split}"] += 1
                    continue
                add(f"{row['id']}#{number}", "redline_agreement", split, *hit, text)
    return out


# --- external datasets, clause type only ------------------------------------


def external_split(key: str) -> str:
    """Keep every clause of one contract on one side."""
    bucket = int(order_key(key)[:8], 16) % 6
    return {0: "validation", 1: "test"}.get(bucket, "train")


def cuad_records(rows: Iterable[dict]):
    for row in rows:
        yield row["label"], clean(row["clause"]), external_split("cuad:" + row["file_name"])


def alea_records(rows: Iterable[dict]):
    for row in rows:
        labels = json.loads(row["gold"]).get("window_labels") or []
        start = re.search(r"^\[1\] ", row["text"], re.M)
        if not labels or not start:
            continue
        parts = re.split(r"^\[(\d+)\] ", row["text"][start.start() :], flags=re.M)
        if [int(n) for n in parts[1::2]] != list(range(1, len(labels) + 1)):
            continue
        split = external_split("alea:" + row["group_id"])
        # The last section runs into the task's own answer text, so leave it out.
        for names, section in list(zip(labels, parts[2::2]))[:-1]:
            if len(names) == 1:
                yield names[0], clean(section), split


def ledgar_records(tables: dict[str, list[dict]], names: list[str]):
    for split, rows in tables.items():
        for row in rows:
            yield names[row["label"]], clean(row["text"]), split


def external_clauses(source: str, records, labels: dict, stats: Counter) -> list[Clause]:
    found: dict[str, dict] = {}
    for name, text, split in records:
        if name not in labels or not LENGTH[0] <= len(text) <= LENGTH[1]:
            continue
        kind, must_contain = labels[name]
        if must_contain and not re.search(must_contain, text, re.I):
            continue
        item = found.setdefault(
            normal(text), {"text": text, "kinds": set(), "splits": set(), "label": name}
        )
        item["kinds"].add(kind)
        item["splits"].add(split)
    pools: dict[tuple[str, str], dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for key in sorted(found, key=order_key):
        item = found[key]
        if len(item["kinds"]) > 1 or len(item["splits"]) > 1:
            stats[f"{source}: dropped, two types or two splits"] += 1
            continue
        pools[(*item["splits"], *item["kinds"])][item["label"]].append(item["text"])

    out = []
    for (split, kind), by_label in sorted(pools.items()):
        cap = EXTERNAL_CAP[split] * (2 if kind == "other" else 1)
        # Take labels in turn, so one common label does not fill the class.
        queues = [(name, iter(texts)) for name, texts in sorted(by_label.items())]
        taken = 0
        while queues and taken < cap:
            for queue in list(queues):
                text = next(queue[1], None)
                if text is None:
                    queues.remove(queue)
                elif taken < cap:
                    taken += 1
                    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
                    out.append(
                        Clause(
                            id=f"{source}-{digest}",
                            source=source,
                            split=split,
                            template=f"{source}.{queue[0]}",
                            text=text,
                            clause_type=kind,
                        )
                    )
    return out


# --- assembly ---------------------------------------------------------------


def unique(clauses: list[Clause], stats: Counter) -> list[Clause]:
    """One row per clause text and split. Repeats add no information and would
    make an evaluation look larger than it is."""
    seen: dict[tuple[str, str], Clause] = {}
    for clause in clauses:
        clause.grams = trigrams(clause.text)
        kept = seen.setdefault((clause.split, normal(clause.text)), clause)
        if kept is not clause:
            stats[f"{clause.source} {clause.split}: repeated text"] += 1
            if (kept.clause_type, kept.decision) != (clause.clause_type, clause.decision):
                raise ValueError(f"{kept.id} and {clause.id} label one text differently")
    return list(seen.values())


def drop_near(clauses: list[Clause], protected: list[Clause], why: str, stats: Counter):
    """Remove clauses that nearly repeat a protected one. The protected set is
    never changed, so a dataset's test rows stay exactly as published."""
    kept = []
    for clause in clauses:
        if any(overlap(clause.grams, other.grams) >= NEAR_DUPLICATE for other in protected):
            stats[f"{clause.source} {clause.split}: near-copy of {why}"] += 1
        else:
            kept.append(clause)
    return kept


def cap_templates(clauses: list[Clause], stats: Counter) -> list[Clause]:
    kept, count = [], Counter()
    for clause in sorted(clauses, key=lambda c: order_key(c.id)):
        count[clause.template] += 1
        if count[clause.template] <= TEMPLATE_CAP:
            kept.append(clause)
        else:
            stats[f"{clause.source} train: over {TEMPLATE_CAP} per wording"] += 1
    return kept


def one_row(pb: dict, clause: Clause, split: str, rule: str | None, answer: dict) -> dict:
    """A clause-type row when `rule` is None, else a row for that rule."""
    if rule is None:
        state = P.render_type_prompt(pb, clause.text, clause.language)
    else:
        state = P.render_prompt(pb, rule, clause.text, clause.language)
    return {
        "id": f"{clause.id}:{rule or 'type'}",
        "source": clause.source,
        "split": split,
        "template": clause.template,
        "task": "rule" if rule else "clause_type",
        "rule": rule,
        "clause_type": clause.clause_type,
        "clause_types": clause.clause_types,
        "language": clause.language,
        "needs_lawyer_review": clause.needs_lawyer_review,
        "state": state,
        "questions": P.rule_questions(pb) if rule else P.type_questions(pb),
        **answer,
    }


def to_rows(pb: dict, mapping: dict, clause: Clause, split: str) -> list[dict]:
    types = clause.clause_types
    # `expected` holds one answer, so a two-topic clause uses Laya's `gold` form.
    if len(types) == 1:
        answer = {"expected": {P.CLAUSE_TYPE_ID: types[0]}}
    else:
        shares = {t: 1 / len(types) for t in types}
        answer = {"gold": {P.CLAUSE_TYPE_ID: {"probabilities": shares}}}
    rows = [one_row(pb, clause, split, None, answer)]
    if clause.decision:
        risk = P.rule(pb, clause.rule)["risk"][clause.decision]
        policy = mapping["review_rule"]
        expected = {
            "decision": clause.decision,
            # Laya reads a score answer as the level's index.
            "risk": pb["output_contract"]["risk"]["levels"].index(risk),
            "review": clause.decision in policy["decisions"] or risk in policy["risks"],
        }
        rows.append(one_row(pb, clause, split, clause.rule, {"expected": expected}))
    return rows


# --- unlabelled transfer set ------------------------------------------------


class NearIndex:
    """Finds a near-copy without comparing against every clause."""

    def __init__(self, clauses: Iterable[Clause] = ()):
        self.sizes: list[int] = []
        self.where: dict[str, list[int]] = defaultdict(list)
        for clause in clauses:
            self.add(clause)

    def add(self, clause: Clause) -> None:
        for gram in clause.grams:
            self.where[gram].append(len(self.sizes))
        self.sizes.append(len(clause.grams))

    def has(self, clause: Clause) -> bool:
        shared = Counter(i for gram in clause.grams for i in self.where.get(gram, ()))
        size = len(clause.grams)
        return any(n / max(1, min(size, self.sizes[i])) >= NEAR_DUPLICATE for i, n in shared.items())


def transfer_clauses(base: list[Clause], sealed: list[Clause], records: dict, stats: Counter):
    """Clauses for a teacher model to label: our training clauses, then CUAD and
    ALEA training contracts beyond the per-class caps."""
    labels = {"cuad": CUAD_LABELS, "alea": ALEA_LABELS}
    protected, kept = NearIndex(sealed), NearIndex(base)
    out = list(base)
    for source, cap in TRANSFER_CAP.items():
        found: dict[str, tuple[str, str]] = {}
        held_out = set()
        for name, text, split in records[source]:
            if split != "train":
                held_out.add(normal(text))
            elif name not in NOT_CLAUSES and LENGTH[0] <= len(text) <= LENGTH[1]:
                found.setdefault(normal(text), (name, text))
        by_label: dict[str, list[str]] = defaultdict(list)
        for key in sorted(found, key=order_key):
            if key not in held_out:
                by_label[found[key][0]].append(found[key][1])
        queues = [(name, iter(texts)) for name, texts in sorted(by_label.items())]
        taken = 0
        while queues and taken < cap:
            for queue in list(queues):
                text = next(queue[1], None)
                if text is None:
                    queues.remove(queue)
                    continue
                kind, must_contain = labels[source].get(queue[0], (None, None))
                if must_contain and not re.search(must_contain, text, re.I):
                    kind = None
                digest = hashlib.sha256(text.encode()).hexdigest()[:12]
                clause = Clause(
                    f"{source}-{digest}", source, "train", f"{source}.{queue[0]}", text, kind
                )
                clause.grams = trigrams(text)
                if protected.has(clause):
                    stats[f"transfer {source}: near-copy of a held-out clause"] += 1
                elif kept.has(clause):
                    stats[f"transfer {source}: near-copy of a kept clause"] += 1
                elif taken < cap:
                    taken += 1
                    kept.add(clause)
                    out.append(clause)
    return out


def transfer_rows(pb: dict, clause: Clause) -> list[dict]:
    """The same questions with no answers. `clause_type` is a source hint only."""
    rules = [rule["id"] for rule in pb["rules"]]
    by_type = {rule["clause_type"]: rule["id"] for rule in pb["rules"]}
    # With no label to go by, pick a rule that is fixed for the clause.
    fallback = rules[int(order_key("rule:" + clause.id)[:8], 16) % len(rules)]
    rule = clause.rule or by_type.get(clause.clause_type, fallback)
    return [one_row(pb, clause, "transfer", asked, {}) for asked in (None, rule)]


def benchmark_clauses() -> list[Clause]:
    path = TRAINING / "bench" / "contract40.py"
    spec = importlib.util.spec_from_file_location("contract40", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [
        Clause(f"bench#{n}", "bench", "bench", "bench", c.text, c.types[0], grams=trigrams(c.text))
        for n, c in enumerate(module.CLAUSES, 1)
    ]


def assemble(pb: dict, mapping: dict, redline: list[Clause], external: dict[str, list[Clause]]):
    """Returns ({arm: {"train", "val"}}, {eval name: clauses}, transfer inputs, stats).

    The transfer inputs are our training clauses before the per-wording cap, and
    every clause the transfer set must stay clear of."""
    stats: Counter = Counter()
    ours = [
        Clause(
            id=f"{item.template}#{hashlib.sha256(item.text.encode()).hexdigest()[:8]}",
            source=item.source,
            split={"train": "train", "validation": "validation", "heldout": "heldout"}[item.split],
            template=item.template,
            text=item.text,
            clause_type=item.types[0] if item.types else P.rule(pb, item.rule)["clause_type"],
            second_type=item.types[1] if item.types else None,
            language=item.language,
            rule=item.rule,
            decision=item.decision,
            # Our own labels: no lawyer has confirmed any of them.
            needs_lawyer_review=True,
        )
        for item in synthetic.clauses(pb, SEED)
    ]
    everything = unique([*redline, *ours], stats)
    by_split = {
        name: [c for c in everything if c.split == name]
        for name in ("train", "validation", "test", "heldout")
    }
    test, heldout = by_split["test"], by_split["heldout"]
    sealed = [*test, *heldout]
    val = drop_near(by_split["validation"], sealed, "a test clause", stats)
    train = drop_near(by_split["train"], sealed, "a test clause", stats)
    # The 40-clause benchmark contract also stays unseen.
    bench = benchmark_clauses()
    val = drop_near(val, bench, "the benchmark contract", stats)
    train = drop_near(train, bench, "the benchmark contract", stats)
    train = drop_near(train, val, "a validation clause", stats)
    own_train = train
    train = cap_templates(train, stats)

    arms = {}
    known = {normal(c.text) for c in everything}
    pools: dict[str, list[Clause]] = {}
    for source, clauses in external.items():
        fresh = []
        for clause in clauses:
            key = normal(clause.text)
            if key in known:
                stats[f"{source}: text already in another source"] += 1
                continue
            known.add(key)
            clause.grams = trigrams(clause.text)
            fresh.append(clause)
        pools[source] = fresh
    # Real US contract clauses for the clause-type step only. No arm trains on
    # them, so every arm can be scored on the same rows.
    foreign = [c for pool in pools.values() for c in pool if c.split == "test"]
    foreign = drop_near(foreign, sealed, "a test clause", stats)
    sealed += foreign
    for source, pool in pools.items():
        rest = [c for c in pool if c.split != "test"]
        rest = drop_near(rest, bench, "the benchmark contract", stats)
        pools[source] = drop_near(rest, sealed, "a test clause", stats)
    for arm, sources in ARMS.items():
        extra = [c for source in sources for c in pools.get(source, [])]
        arm_val = [*val, *(c for c in extra if c.split == "validation")]
        arm_train = [*train, *(c for c in extra if c.split == "train")]
        added = [c for c in arm_train if c.source in sources]
        arm_train = [*train, *drop_near(added, arm_val, f"{arm} validation", stats)]
        arms[arm] = {"train": arm_train, "val": arm_val}
    evals = {
        "val": val,
        "test": test,
        "heldout_synthetic": heldout,
        "external_type_test": foreign,
    }
    held_out = [*sealed, *bench, *(c for part in arms.values() for c in part["val"])]
    held_out = list({c.id: c for c in held_out}.values())
    return arms, evals, (own_train, held_out), stats


def summary(clauses: list[Clause]) -> dict:
    count = lambda values: dict(sorted(Counter(values).items()))
    decided = [c for c in clauses if c.decision]
    return {
        "clauses": len(clauses),
        "rule_rows": len(decided),
        "by_source": count(c.source for c in clauses),
        "by_clause_type": count(t for c in clauses for t in c.clause_types or ["unlabelled"]),
        "two_topic_clauses": count("+".join(c.clause_types) for c in clauses if c.second_type),
        "by_language": count(c.language for c in clauses),
        "by_rule_and_decision": count(f"{c.rule}:{c.decision}" for c in decided),
        "needs_lawyer_review": sum(c.needs_lawyer_review for c in clauses),
    }


def gaps(pb: dict, clauses: list[Clause]) -> dict:
    types = {t for c in clauses for t in c.clause_types}
    cells = {(c.rule, c.decision) for c in clauses}
    labels = pb["output_contract"]["decision"]["labels"]
    return {
        "clause_types": [t["id"] for t in pb["clause_types"]["options"] if t["id"] not in types],
        "rule_and_decision": [
            f"{r['id']}:{d}" for r in pb["rules"] for d in labels if (r["id"], d) not in cells
        ],
    }


def download(source: str, name: str) -> Path:
    from huggingface_hub import hf_hub_download

    pin = SOURCES[source]
    return Path(
        hf_hub_download(pin["repo"], name, repo_type="dataset", revision=pin["revision"])
    )


def table(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def build(out: Path = OUT) -> dict:
    pb, mapping = P.load(), load_mapping()
    stats: Counter = Counter()
    rows = {
        split: table(download("redline", f"redline/{split}.parquet"))
        for split in ("train", "validation", "test")
    }
    registry = download("redline", "redline/src/registry.py").read_text(encoding="utf-8")
    redline = redline_clauses(rows, registry, mapping, stats)

    single = "data/train-00000-of-00001.parquet"
    ledgar = {
        split: download("ledgar", f"ledgar/{split}-00000-of-00001.parquet")
        for split in ("train", "validation", "test")
    }
    info = json.loads(pq.read_schema(ledgar["train"]).metadata[b"huggingface"])
    names = info["info"]["features"]["label"]["names"]
    records = {
        "cuad": list(cuad_records(table(download("cuad", single)))),
        "alea": list(alea_records(table(download("alea", single)))),
    }
    external = {
        "cuad": external_clauses("cuad", records["cuad"], CUAD_LABELS, stats),
        "alea": external_clauses("alea", records["alea"], ALEA_LABELS, stats),
        "ledgar": external_clauses(
            "ledgar",
            ledgar_records({s: table(p) for s, p in ledgar.items()}, names),
            LEDGAR_LABELS,
            stats,
        ),
    }
    arms, evals, (own_train, held_out), more = assemble(pb, mapping, redline, external)
    stats += more
    transfer = transfer_clauses(own_train, held_out, records, stats)

    files = {}

    def write(name: str, clauses: list[Clause], rows_of) -> None:
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # A fixed shuffle: training frameworks that read in order still see a mix.
        ordered = sorted(clauses, key=lambda c: order_key(c.id))
        text = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for clause in ordered
            for row in rows_of(clause)
        )
        path.write_bytes(text.encode("utf-8"))
        files[name] = {
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "rows": text.count("\n"),
            **summary(clauses),
        }

    for arm, parts in arms.items():
        for part, clauses in parts.items():
            write(f"{arm}/{part}.jsonl", clauses, partial(to_rows, pb, mapping, split=part))
    for name, clauses in evals.items():
        write(f"eval/{name}.jsonl", clauses, partial(to_rows, pb, mapping, split=name))
    write("distill/transfer.jsonl", transfer, partial(transfer_rows, pb))
    # These rows carry no answers, so the decisions `summary` counts are not in them.
    entry = files["distill/transfer.jsonl"]
    entry["rule_rows"] = len(transfer)
    del entry["by_rule_and_decision"]

    manifest = {
        "seed": SEED,
        "playbook_version": pb["version"],
        "mapping_version": mapping["version"],
        "sources": SOURCES,
        "published_rows": {
            split: dict(Counter(row["task"] for row in items)) for split, items in rows.items()
        },
        "files": files,
        "not_covered": {
            **{f"{arm}/train": gaps(pb, parts["train"]) for arm, parts in arms.items()},
            **{f"eval/{name}": gaps(pb, clauses) for name, clauses in evals.items()},
        },
        "dropped": dict(sorted(stats.items())),
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (out / "manifest.json").write_bytes(text.encode("utf-8"))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = build(args.out)
    for name, info in manifest["files"].items():
        print(f"{name:36} {info['clauses']:5} clauses {info['rule_rows']:4} rule rows  {info['sha256'][:12]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
