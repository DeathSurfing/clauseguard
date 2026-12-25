"""The pinned Laya source and base checkpoint, in one place.

The commit is the one `Cargo.lock` pins, so training, export and serving use the
same tokenisation, sequence layout and calibration code.
"""

import os
import subprocess
import sys
from pathlib import Path

LAYA_REPO = "https://github.com/NandhaKishorM/laya"
LAYA_COMMIT = "a105ae3e720666d8b75907ce2e77576344829718"
BASE_REPO = "convaiinnovations/laya"
BASE_REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
BASE_SUBFOLDER = "multilingual"

TRAINING = Path(__file__).resolve().parent.parent
BUILD = TRAINING / "build"


def _git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def laya_source() -> Path:
    """The Laya checkout at the pinned commit. `LAYA_SRC` overrides where it is."""
    path = Path(os.environ.get("LAYA_SRC") or BUILD / "laya")
    if not path.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", LAYA_REPO, str(path))
        _git("checkout", "--quiet", LAYA_COMMIT, cwd=path)
    head = _git("rev-parse", "HEAD", cwd=path)
    if head != LAYA_COMMIT:
        raise SystemExit(f"{path} is at {head}, but ClauseGuard pins Laya {LAYA_COMMIT}")
    return path


def use_laya() -> Path:
    """Put the pinned Laya first on the import path."""
    path = laya_source()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def base_checkpoint() -> Path:
    """The untuned multilingual checkpoint, downloaded once at the pinned revision."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(BASE_REPO, revision=BASE_REVISION, allow_patterns=[BASE_SUBFOLDER + "/*"])
    return Path(root) / BASE_SUBFOLDER


def checkpoint_dir(name) -> Path:
    """`base`, a run name under build/runs, or a path."""
    if str(name) == "base":
        return base_checkpoint()
    for candidate in (Path(name), BUILD / "runs" / str(name)):
        if (candidate / "rl_agent_config.json").is_file():
            return candidate
    raise SystemExit(f"no checkpoint at {name} or {BUILD / 'runs' / str(name)}")
