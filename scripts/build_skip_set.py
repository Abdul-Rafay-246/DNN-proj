"""Build the skip-frame large-motion shifted test set ("test_skip") from the test_id sequences ONLY.

Triplet = (t-k, t, t+k): the model sees frames t-k and t+k, and the ground truth is the real frame t.
Larger k means bigger motion, more occlusion and less linear motion, on the SAME scenes as test_id.
So any quality drop compared with test_id is caused by motion, not by content.

    python scripts/build_skip_set.py --probe     # measure motion for k = 1..5 and choose k (input frames only)
    python scripts/build_skip_set.py             # build data/processed/test_skip/ with the k in configs/shift_skip.yaml

How k is chosen: the target is about 3x the median I0->I1 motion of test_id at k=1, measured with the same
Farneback flow as scripts/analyze_data.py on INPUT frames only. No model and no metric is involved, so this is
not tuning on the test set. After building, run scripts/lock_shift.py --set skip before any training.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_data import raft_motion  # noqa: E402
from src.utils import DATA, ROOT  # noqa: E402

SRC = DATA / "processed" / "test_id"
OUT = DATA / "processed" / "test_skip"
CFG = ROOT / "configs" / "shift_skip.yaml"
TARGET_RATIO = 3.0


def sequence_ranges():
    """[(start, end)] frame-index ranges of each test_id sequence (recovered from the k=1 triplets)."""
    tri = np.load(SRC / "triplets.npy")
    ranges, s, prev = [], tri[0, 0], tri[0, 1]
    for a, b, _ in tri[1:]:
        if b != prev + 1:                     # jump = a new sequence starts
            ranges.append((s, prev + 2))
            s = a
        prev = b
    ranges.append((s, prev + 2))
    return ranges


def triplets_for_k(ranges, k):
    return [(t - k, t, t + k) for s, e in ranges for t in range(s + k, e - k)]


def probe(n_anchor=200, k_max=5):
    """Paired design: the SAME middle frames t are used for every k, so only k changes (no sampling noise).
    Motion is measured with RAFT (Farneback saturated on large motion, see analyze_data.raft_motion)."""
    fr = np.load(SRC / "frames.npy", mmap_mode="r")
    ranges = sequence_ranges()
    anchors = [t for s, e in ranges for t in range(s + k_max, e - k_max)]     # t valid for every k
    rng = np.random.default_rng(0)
    anchors = sorted(rng.permutation(anchors)[:n_anchor])
    res = {}
    for k in range(1, k_max + 1):
        m = [raft_motion(np.asarray(fr[t - k]), np.asarray(fr[t + k]))[0] for t in anchors]
        res[k] = {"n_triplets": len(triplets_for_k(ranges, k)), "median_motion_px": float(np.median(m)),
                  "mean_motion_px": float(np.mean(m))}
    base = res[1]["median_motion_px"]
    for k, v in res.items():
        v["ratio_vs_k1"] = v["median_motion_px"] / base
        print(f"k={k}: {v['n_triplets']} triplets, median motion {v['median_motion_px']:.1f}px "
              f"(mean {v['mean_motion_px']:.1f}), ratio {v['ratio_vs_k1']:.2f}")
    k_best = min(res, key=lambda k: abs(res[k]["ratio_vs_k1"] - TARGET_RATIO))
    CFG.write_text(yaml.safe_dump({
        "name": "test_skip",
        "description": "Large-motion shift: (t-k, t, t+k) triplets from test_id sequences only. LOCKED.",
        "source_split": "test_id", "k": int(k_best), "target_motion_ratio": TARGET_RATIO,
        "probe": {int(k): v for k, v in res.items()}}, sort_keys=False))
    print(f"chosen k = {k_best} -> {CFG}")


def build():
    cfg = yaml.safe_load(CFG.read_text())
    k = cfg["k"]
    assert cfg["source_split"] == "test_id"
    train_seqs = set(json.loads((DATA / "processed" / "train" / "seqs.json").read_text())["sequences"])
    val_seqs = set(json.loads((DATA / "processed" / "val" / "seqs.json").read_text())["sequences"])
    test_seqs = json.loads((SRC / "seqs.json").read_text())["sequences"]
    assert not (set(test_seqs) & (train_seqs | val_seqs)), "leak: test_id sequence also in train/val"
    fr = np.load(SRC / "frames.npy", mmap_mode="r")
    tri = triplets_for_k(sequence_ranges(), k)
    used = sorted({i for t in tri for i in t})
    remap = {old: new for new, old in enumerate(used)}
    OUT.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(OUT / "frames.npy", mode="w+", dtype=np.uint8, shape=(len(used),) + fr.shape[1:])
    for new, old in enumerate(used):
        out[new] = fr[old]
    out.flush()
    np.save(OUT / "triplets.npy", np.asarray([[remap[i] for i in t] for t in tri], dtype=np.int64))
    (OUT / "seqs.json").write_text(json.dumps({"sequences": test_seqs, "k": k, "n_frames": len(used),
                                               "n_triplets": len(tri), "source_split": "test_id"}, indent=2))
    print(f"test_skip: k={k}, {len(test_seqs)} sequences (all from test_id), {len(used)} frames, {len(tri)} triplets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    probe() if a.probe else build()
