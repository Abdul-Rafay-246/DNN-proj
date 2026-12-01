"""Turn DAVIS-2017 480p JPEG sequences into a fast uint8 cache + triplet index, split BY SEQUENCE.

Output per split (train / val / test_id) in data/processed/<split>/:
  frames.npy    uint8 memmap, shape (N_frames, 480, 854, 3)  - each frame stored once
  triplets.npy  int64 (N_triplets, 3) rows of frame indices (i0, gt, i1) = (t-1, t, t+1)
  seqs.json     which sequences went into this split (for the report)

Why a cache: decoding 3 JPEGs per sample would make the GPU wait on the CPU.
Reading a slice of a memory-mapped .npy file is almost free.

Why frames are stored once: a triplet only references 3 indices, so we don't keep 3 copies of every frame.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "davis" / "DAVIS" / "JPEGImages" / "480p"
OUT = ROOT / "data" / "processed"
H, W = 480, 854                  # DAVIS 480p size; the few odd-sized sequences are resized to this
SPLIT_SEED = 0                   # fixed: the split never changes between runs
N_VAL, N_TEST = 8, 12            # sequences; everything else is train


def main() -> None:
    seqs = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    rng = random.Random(SPLIT_SEED)
    order = seqs[:]
    rng.shuffle(order)
    splits = {"val": sorted(order[:N_VAL]), "test_id": sorted(order[N_VAL:N_VAL + N_TEST]),
              "train": sorted(order[N_VAL + N_TEST:])}
    assert not (set(splits["train"]) & set(splits["val"]) | set(splits["train"]) & set(splits["test_id"])
                | set(splits["val"]) & set(splits["test_id"])), "sequence leakage between splits"

    resized = []
    for split, names in splits.items():
        d = OUT / split
        d.mkdir(parents=True, exist_ok=True)
        files = {n: sorted((SRC / n).glob("*.jpg")) for n in names}
        n_frames = sum(len(v) for v in files.values())
        frames = np.lib.format.open_memmap(d / "frames.npy", mode="w+", dtype=np.uint8, shape=(n_frames, H, W, 3))
        triplets, k = [], 0
        for n in tqdm(names, desc=split):
            start = k
            for f in files[n]:
                img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
                if img.shape[:2] != (H, W):
                    resized.append(n)
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                frames[k] = img
                k += 1
            # triplets never cross a sequence boundary
            triplets += [(i - 1, i, i + 1) for i in range(start + 1, k - 1)]
        frames.flush()
        np.save(d / "triplets.npy", np.asarray(triplets, dtype=np.int64))
        (d / "seqs.json").write_text(json.dumps({"sequences": names, "n_frames": n_frames,
                                                 "n_triplets": len(triplets)}, indent=2))
        print(f"{split}: {len(names)} sequences, {n_frames} frames, {len(triplets)} triplets")
    if resized:
        print("resized to 854x480:", sorted(set(resized)))


if __name__ == "__main__":
    sys.exit(main())
