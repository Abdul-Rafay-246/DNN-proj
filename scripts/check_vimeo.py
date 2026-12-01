"""Integrity check for Vimeo-90K triplet (required before using ANY copy: official zip, our Colab subset, or a mirror).

    python scripts/check_vimeo.py path/to/vimeo_triplet.zip            # check the full official zip
    python scripts/check_vimeo.py path/to/vimeo_triplet                # check an extracted folder
    python scripts/check_vimeo.py path --subset                        # our subset: lists complete, but only the
                                                                       # folders in tri_trainlist_subset.txt exist

Checks:
  1. tri_trainlist.txt has 51,313 lines (the paper says 51,312; see EXPECTED) and tri_testlist.txt has 3,782 lines;
  2. every listed folder sequences/xxxxx/xxxx has im1.png, im2.png and im3.png, each 448x256 (read from the PNG header);
  3. no test triplet ID (xxxxx/xxxx) appears in the train list. Also reported, for information: how many of the
     5-digit top-level groups appear in both lists;
  4. (folder mode) SHA-256 of both list files, so the report shows exactly which lists were used.
Writes the report to results/data_checks/vimeo_integrity.txt (or --out). Exit code 1 if any check fails.
"""
import argparse
import hashlib
import struct
import sys
import zipfile
from datetime import datetime
from pathlib import Path

# Train list: the paper reports 51,312 triplets, but the list file we checked (Kaggle mirror of the full official set,
# with the original CSAIL readme) has 51,313 well-formed, unique, sorted IDs. Accepted by the team on 2026-12-01 and
# recorded in RESULTS.md Limitations. The other checks (images, sizes, no train/test overlap) are unchanged.
EXPECTED = {"tri_trainlist.txt": 51313, "tri_testlist.txt": 3782}
SIZE = (448, 256)
ROOT = Path(__file__).resolve().parents[1]


class Source:
    """Uniform read access to a zip or a folder. `prefix` = path of the vimeo_triplet folder inside the zip."""

    def __init__(self, path: Path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        if self.zip:
            names = self.zip.namelist()
            lst = next(n for n in names if n.endswith("tri_trainlist.txt"))
            self.prefix = lst[: -len("tri_trainlist.txt")]
            self.names = set(names)

    def read(self, rel: str, n: int | None = None) -> bytes:
        if self.zip:
            with self.zip.open(self.prefix + rel) as f:
                return f.read(n) if n else f.read()
        with open(self.path / rel, "rb") as f:
            return f.read(n) if n else f.read()

    def exists(self, rel: str) -> bool:
        return (self.prefix + rel) in self.names if self.zip else (self.path / rel).exists()


def png_size(header: bytes) -> tuple[int, int]:
    assert header[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    w, h = struct.unpack(">II", header[16:24])
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--subset", action="store_true", help="image check only for tri_trainlist_subset.txt + test list")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "data_checks" / "vimeo_integrity.txt")
    a = ap.parse_args()
    src = Source(a.path)
    rep, ok = [f"Vimeo-90K triplet integrity check, {datetime.now():%Y-%m-%d %H:%M}", f"source: {a.path}", ""], True

    lists = {}
    for name, n_exp in EXPECTED.items():
        raw = src.read(name)
        ids = [l.strip() for l in raw.decode().splitlines() if l.strip()]
        lists[name] = ids
        good = len(ids) == n_exp and len(set(ids)) == len(ids)
        ok &= good
        rep.append(f"[{'PASS' if good else 'FAIL'}] {name}: {len(ids)} lines ({len(set(ids))} unique), expected {n_exp}; "
                   f"sha256 {hashlib.sha256(raw).hexdigest()[:16]}...")

    train, test = set(lists["tri_trainlist.txt"]), set(lists["tri_testlist.txt"])
    overlap = train & test
    ok &= not overlap
    rep.append(f"[{'PASS' if not overlap else 'FAIL'}] test IDs also in train list: {len(overlap)} {sorted(overlap)[:5]}")
    g_tr, g_te = {i.split('/')[0] for i in train}, {i.split('/')[0] for i in test}
    rep.append(f"[INFO] 5-digit groups: train {len(g_tr)}, test {len(g_te)}, in both {len(g_tr & g_te)} "
               "(groups are folders of clips; the official split is defined at clip level xxxxx/xxxx)")

    if a.subset:
        sub = [l.strip() for l in src.read("tri_trainlist_subset.txt").decode().splitlines() if l.strip()]
        ok &= set(sub) <= train
        rep.append(f"[{'PASS' if set(sub) <= train else 'FAIL'}] subset list: {len(sub)} IDs, all from the train list")
        check_ids = sub + lists["tri_testlist.txt"]
    else:
        check_ids = lists["tri_trainlist.txt"] + lists["tri_testlist.txt"]

    missing, bad_size = [], []
    for k, tid in enumerate(check_ids):
        for im in ("im1.png", "im2.png", "im3.png"):
            rel = f"sequences/{tid}/{im}"
            if not src.exists(rel):
                missing.append(rel)
                continue
            wh = png_size(src.read(rel, 24))
            if wh != SIZE:
                bad_size.append((rel, wh))
        if k % 5000 == 0:
            print(f"  checked {k}/{len(check_ids)} triplets", flush=True)
    ok &= not missing and not bad_size
    rep.append(f"[{'PASS' if not missing else 'FAIL'}] folders checked: {len(check_ids)}; missing images: {len(missing)} {missing[:3]}")
    rep.append(f"[{'PASS' if not bad_size else 'FAIL'}] images not {SIZE[0]}x{SIZE[1]}: {len(bad_size)} {bad_size[:3]}")
    rep += ["", "OVERALL: " + ("PASS" if ok else "FAIL")]
    text = "\n".join(rep) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
