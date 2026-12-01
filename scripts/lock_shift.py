"""Append a shifted test set to data/LOCKED_SHIFT.txt (SHA-256 of every file, paths relative to data/).

    python scripts/lock_shift.py --set snu
    python scripts/lock_shift.py --set skip

Refuses to re-lock a set that is already locked. Run right after the set is built, BEFORE any training.

--migrate: one-off conversion of the first lock file, which stored SNU paths relative to data/raw/snufilm.
It re-verifies every hash against the files on disk before rewriting, so the lock cannot be weakened by it.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.locked import DATA, LOCK_FILE, SETS, entries_for, set_files, sha256  # noqa: E402


def migrate():
    lines = LOCK_FILE.read_text(encoding="utf-8").splitlines()
    out, n = [], 0
    for line in lines:
        if line.startswith("#") or not line:
            out.append(line)
            continue
        h, rel = line.split("  ", 1)
        if rel.startswith("raw/"):
            out.append(line)
            continue
        if sha256(SETS["snu"] / rel) != h:
            sys.exit(f"hash mismatch for {rel} - refusing to migrate")
        out.append(f"{h}  raw/snufilm/{rel}")
        n += 1
    out.insert(0, f"# Lock format v2 (paths relative to data/). Migrated {n} SNU entries on "
                  f"{datetime.now():%Y-%m-%d %H:%M} after re-verifying every hash.")
    LOCK_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"migrated {n} entries")


def lock(name):
    if entries_for(name):
        sys.exit(f"set '{name}' already locked - not re-locking.")
    files = set_files(name)
    lines = [f"# set '{name}': {len(files)} files, locked {datetime.now():%Y-%m-%d %H:%M}. "
             "Never used for training/tuning; read only via src.locked.open_locked(final=True)."]
    lines += [f"{sha256(p)}  {p.relative_to(DATA).as_posix()}" for p in files]
    with open(LOCK_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"locked set '{name}': {len(files)} files -> {LOCK_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--migrate", action="store_true")
    a = ap.parse_args()
    migrate() if a.migrate else lock(a.set)
