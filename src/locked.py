"""Guard for the LOCKED shifted test sets. Course rule: never used for training or tuning, evaluated once at the end.

Locked sets (all are shifted test sets once Vimeo-90K is the training set):
  "snu"        - SNU-FILM Hard/Extreme (data/raw/snufilm)               -> camera / resolution / source shift
  "skip"       - skip-frame set from DAVIS test_id (processed/test_skip) -> motion shift on the same scenes
  "davis_test" - DAVIS test_id, 12 clips (processed/test_id)           -> real-world video, different source
The other 78 DAVIS clips (train + val) were used during development, so they are NOT locked and are reported
only as extra context, with a caveat.

How it is enforced:
  * scripts/lock_shift.py --set <name> appends SHA-256 hashes of every file of that set to data/LOCKED_SHIFT.txt
    (paths relative to data/). A set that is already locked cannot be re-locked.
  * Code may read a locked set only through open_locked(name, final=...):
      - final=False -> raises an error (so it cannot be used by accident while tuning);
      - final=True  -> checks the hashes (the data was not modified) and appends a timestamped line to
                       results/final_eval_log.txt, so every touch of a test set is on record.
  * analysis_only=True: dataset statistics on INPUT frames only (motion/brightness/resolution). No evaluated model,
    no quality metric, so nothing can be tuned on it. Also logged, with mode "analysis".
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

from .utils import DATA, RESULTS, git_hash

SETS = {"snu": DATA / "raw" / "snufilm",                # camera / resolution shift
        "skip": DATA / "processed" / "test_skip",       # motion shift on DAVIS test_id scenes
        "davis_test": DATA / "processed" / "test_id"}   # DAVIS test_id (12 clips): source shift once Vimeo is train
SNU_DIR = SETS["snu"]
LOCK_FILE = DATA / "LOCKED_SHIFT.txt"
FINAL_LOG = RESULTS / "final_eval_log.txt"


class LockedTestSetError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def set_files(name: str) -> list[Path]:
    root = SETS[name]
    exts = {".png", ".txt"} if name == "snu" else {".npy", ".json"}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in exts)


def read_lock() -> dict[str, str]:
    """{path relative to data/: sha256}"""
    out = {}
    if LOCK_FILE.exists():
        for line in LOCK_FILE.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                h, rel = line.split("  ", 1)
                out[rel] = h
    return out


def entries_for(name: str) -> dict[str, str]:
    prefix = SETS[name].relative_to(DATA).as_posix() + "/"
    return {rel: h for rel, h in read_lock().items() if rel.startswith(prefix)}


def open_locked(name: str = "snu", final: bool = False, purpose: str = "", analysis_only: bool = False) -> Path:
    """Return the root of a locked set, but only for a final evaluation (or input-only analysis), and log it."""
    if name not in SETS:
        raise KeyError(name)
    if not final and not analysis_only:
        raise LockedTestSetError(
            f"'{name}' is a LOCKED shifted test set. It may only be read in the final evaluation "
            "(pass --final). Use the 'val' split for any tuning.")
    expected = entries_for(name)
    if not expected:
        raise LockedTestSetError(f"set '{name}' is not in {LOCK_FILE.name} - run scripts/lock_shift.py --set {name}")
    bad = [rel for rel, h in expected.items() if sha256(DATA / rel) != h]
    if bad:
        raise LockedTestSetError(f"{len(bad)} locked files changed since locking, e.g. {bad[:3]}")
    FINAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FINAL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "set": name,
                            "mode": "final" if final else "analysis",
                            "purpose": purpose, "git": git_hash(), "n_files": len(expected)}) + "\n")
    return SETS[name]
