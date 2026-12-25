"""Pick the data arm on validation: `python -m cgtrain.choose`.

The rule was fixed before any result was read:

1. Every seed of every arm answers the same rows, `core_cuad_alea/val.jsonl`. Its
   loss is averaged over (question, source) groups, so no large source decides.
2. The arm with the lowest mean loss over its seeds wins.
3. LEDGAR's licence is unclear. If its arm wins by less than the spread between
   seeds, the best arm without it is used.
4. Within the arm, the seed with the lowest loss is the checkpoint.
"""

import json
from collections import defaultdict

import numpy as np

from .calibrate import macro_loss, validation_summary
from .laya_src import BUILD
from .predict import predict_rows, read_rows

UNCLEAR_LICENCE = "ledgar"


def choose(losses):
    """`(arm, seed)` from `{arm: {seed: loss}}`."""
    mean = {arm: float(np.mean(list(seeds.values()))) for arm, seeds in losses.items()}
    ranked = sorted(mean, key=mean.get)
    arm = ranked[0]
    if UNCLEAR_LICENCE in arm:
        clean = next(name for name in ranked if UNCLEAR_LICENCE not in name)
        spread = max(np.std(list(losses[name].values()), ddof=1) for name in (arm, clean))
        if mean[clean] - mean[arm] < spread:
            arm = clean
    return arm, min(losses[arm], key=losses[arm].get)


def main():
    rows = read_rows(BUILD / "data" / "core_cuad_alea" / "val.jsonl")
    losses, detail = defaultdict(dict), {}
    for folder in sorted((BUILD / "runs").glob("std-*-s*")):
        if not (folder / "run.json").is_file():
            continue
        arm, seed = folder.name[len("std-"):].rsplit("-s", 1)
        answers, _ = predict_rows(folder.name, rows)
        loss, groups = macro_loss(answers)
        losses[arm][int(seed)] = loss
        detail[folder.name] = {"loss": loss, "by_group": groups, **validation_summary(answers)}
        print(folder.name, round(loss, 4), detail[folder.name]["correct"], flush=True)
    arm, seed = choose(losses)
    result = {"arm": arm, "seed": seed, "run": f"std-{arm}-s{seed}", "losses": losses, "runs": detail}
    (BUILD / "reports").mkdir(parents=True, exist_ok=True)
    (BUILD / "reports" / "choice.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, seeds in losses.items():
        values = list(seeds.values())
        print(f"{name}: mean {np.mean(values):.4f}, range {min(values):.4f} to {max(values):.4f}")
    print("chosen:", result["run"])


if __name__ == "__main__":
    main()
