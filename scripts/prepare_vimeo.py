"""Build the Vimeo-90K caches from the integrity-checked subset zip (or an extracted folder).

    python scripts/check_vimeo.py data/raw/vimeo/vimeo_triplet_subset.zip --subset    # must say OVERALL: PASS
    python scripts/prepare_vimeo.py data/raw/vimeo/vimeo_triplet_subset.zip
    # or a full copy (official zip / Kaggle mirror): 15,000 train IDs are sampled here with the Colab rule
    python scripts/check_vimeo.py data/raw/vimeo/archive.zip
    python scripts/prepare_vimeo.py data/raw/vimeo/archive.zip

Output (same format as the DAVIS caches, so the same CachedTriplets class reads them):
  data/processed/vimeo_train/  frames.npy (N*3, 256, 448, 3) uint8, triplets.npy, ids.json
  data/processed/vimeo_val/    5% of the train subset, held out BY CLIP GROUP (the 5-digit folder xxxxx)
  data/processed/vimeo_test/   the official test list (test_id)

Why val is split by clip group: IDs look like 00042/0371. All clips under 00042 are cut from neighbouring material,
so putting 00042/0371 in train and 00042/0372 in val would leak near-duplicates. The whole group goes to one side.
Each triplet is stored as its own 3 frames (Vimeo triplets do not share frames), ordered (im1, im2, im3) = (I0, GT, I1).
"""
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
CHECK = ROOT / "results" / "data_checks" / "vimeo_integrity.txt"
VAL_FRAC, SEED, N_TRAIN = 0.05, 0, 15000
H, W = 256, 448


class Src:
    def __init__(self, p: Path):
        self.zip = zipfile.ZipFile(p) if p.suffix == ".zip" else None
        self.p = p
        if self.zip:
            lst = next(n for n in self.zip.namelist() if n.endswith("tri_trainlist.txt"))
            self.prefix = lst[: -len("tri_trainlist.txt")]

    def read(self, rel):
        return self.zip.read(self.prefix + rel) if self.zip else (self.p / rel).read_bytes()

    def ids(self, name):
        return [l.strip() for l in self.read(name).decode().splitlines() if l.strip()]


def build(src, ids, name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    fr = np.lib.format.open_memmap(d / "frames.npy", mode="w+", dtype=np.uint8, shape=(3 * len(ids), H, W, 3))
    for k, tid in enumerate(tqdm(ids, desc=name)):
        for j, im in enumerate(("im1.png", "im2.png", "im3.png")):
            img = cv2.imdecode(np.frombuffer(src.read(f"sequences/{tid}/{im}"), np.uint8), cv2.IMREAD_COLOR)
            fr[3 * k + j] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fr.flush()
    np.save(d / "triplets.npy", np.arange(3 * len(ids), dtype=np.int64).reshape(-1, 3))
    (d / "ids.json").write_text(json.dumps({"n_triplets": len(ids), "ids": ids}))
    (d / "seqs.json").write_text(json.dumps({"sequences": sorted({i.split('/')[0] for i in ids}),
                                             "n_triplets": len(ids)}, indent=1))
    print(f"{name}: {len(ids)} triplets, {len({i.split('/')[0] for i in ids})} clip groups")


def main():
    path = Path(sys.argv[1]).resolve()
    rep = CHECK.read_text(encoding="utf-8") if CHECK.exists() else ""
    if "OVERALL: PASS" not in rep or f"source: {Path(sys.argv[1])}" not in rep and f"source: {path}" not in rep:
        sys.exit(f"Run scripts/check_vimeo.py on {sys.argv[1]} first (needs OVERALL: PASS in {CHECK}).")
    src = Src(path)
    has_subset = (src.p / "tri_trainlist_subset.txt").exists() if src.zip is None else \
        (src.prefix + "tri_trainlist_subset.txt") in src.zip.namelist()
    if has_subset:                                     # Colab subset zip: the subset is already chosen
        train_all = src.ids("tri_trainlist_subset.txt")
    else:                                              # full copy (e.g. the Kaggle mirror): same rule as the Colab
        full = src.ids("tri_trainlist.txt")            # notebook, so both routes give the identical 15,000 IDs
        train_all = sorted(random.Random(SEED).sample(full, N_TRAIN))
        sub_file = ROOT / "results" / "data_checks" / "vimeo_train_subset_ids.txt"
        sub_file.write_text("\n".join(train_all) + "\n")
        print(f"sampled {N_TRAIN} of {len(full)} train triplets (random.Random({SEED}).sample) -> {sub_file}")
    test = src.ids("tri_testlist.txt")
    groups = sorted({i.split("/")[0] for i in train_all})
    random.Random(SEED).shuffle(groups)
    val_groups, n = set(), 0
    for g in groups:                                   # add whole groups until >= 5% of triplets
        if n >= VAL_FRAC * len(train_all):
            break
        val_groups.add(g)
        n += sum(1 for i in train_all if i.startswith(g + "/"))
    val = [i for i in train_all if i.split("/")[0] in val_groups]
    train = [i for i in train_all if i.split("/")[0] not in val_groups]
    assert not ({i.split('/')[0] for i in train} & val_groups), "clip-group leak train/val"
    assert not (set(train) | set(val)) & set(test), "test ID in train/val"
    tr_groups_in_test = {i.split('/')[0] for i in train} & {i.split('/')[0] for i in test}
    print(f"train {len(train)}, val {len(val)} ({len(val_groups)} groups), test {len(test)}; "
          f"[info] train clip groups that also contain test clips: {len(tr_groups_in_test)}")
    for ids, name in ((val, "vimeo_val"), (test, "vimeo_test"), (train, "vimeo_train")):
        build(src, ids, name)


if __name__ == "__main__":
    main()
