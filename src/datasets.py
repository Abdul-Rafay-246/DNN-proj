"""Triplet datasets.

A *triplet* is (I0, It, I1): two input frames and the true middle frame (ground truth).
The model sees I0 and I1 and must produce It.

CachedTriplets  - DAVIS splits from data/processed/<split>/ (built by scripts/prepare_davis.py)
SnuFilmTriplets - SNU-FILM, reachable only through src.locked.open_locked()

Training augmentations (the standard VFI set), all applied identically to the 3 frames:
  random crop          -> fixed-size batches, more variety
  horizontal/vertical flip
  temporal reversal    -> swap I0 and I1 (the middle frame is the same); teaches symmetry
  90-degree rotation   -> mixes horizontal and vertical motion
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import DATA


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """H,W,3 uint8 -> 3,H,W float in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div_(255.0)


class CachedTriplets(Dataset):
    def __init__(self, split: str, crop: int | None = None, augment: str = "none", root: Path | None = None):
        d = (root or DATA / "processed") / split
        self.frames_path = d / "frames.npy"
        self._frames = None                    # opened lazily, see `frames`
        self.triplets = np.load(d / "triplets.npy")
        self.crop, self.augment, self.split = crop, augment, split

    @property
    def frames(self):
        """Memory-mapped frames, opened on first use INSIDE each DataLoader worker. On Windows, workers receive
        a pickled copy of the dataset, and pickling an open memmap would copy the whole array (5.7 GB for train)."""
        if self._frames is None:
            self._frames = np.load(self.frames_path, mmap_mode="r")
        return self._frames

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_frames"] = None
        return s

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int):
        a, b, c = self.triplets[idx]
        f0, ft, f1 = self.frames[a], self.frames[b], self.frames[c]
        if self.crop:
            h, w = f0.shape[:2]
            y = random.randint(0, h - self.crop)
            x = random.randint(0, w - self.crop)
            sl = (slice(y, y + self.crop), slice(x, x + self.crop))
            f0, ft, f1 = f0[sl], ft[sl], f1[sl]
        if self.augment == "full":
            if random.random() < 0.5:
                f0, ft, f1 = f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
            if random.random() < 0.5:
                f0, ft, f1 = f0[::-1], ft[::-1], f1[::-1]
            if random.random() < 0.5:
                f0, f1 = f1, f0
            k = random.randint(0, 3)
            if k:
                f0, ft, f1 = (np.rot90(x, k) for x in (f0, ft, f1))
        return {"i0": to_tensor(f0), "gt": to_tensor(ft), "i1": to_tensor(f1), "idx": idx}


# ------------------------------------------------------------------------------ split registry
# One place that maps split names to data folders. LOCKED splits can only be opened through
# src.locked.open_locked (which refuses without --final and logs every access).
SPLITS = {
    # name           (folder under data/processed, locked set name or None, role)
    "vimeo_train": ("vimeo_train", None, "training data (main)"),
    "vimeo_val": ("vimeo_val", None, "tuning / early stopping / thresholds (5% of Vimeo train list, by clip group)"),
    "vimeo_test": ("vimeo_test", None, "test_id: official Vimeo test list"),
    "davis_train": ("train", None, "development only (used while debugging); extra context"),
    "davis_val": ("val", None, "development only (used while debugging); extra context"),
    "davis_test": ("test_id", "davis_test", "LOCKED shift: real-world video, 12 DAVIS clips"),
    "skip": ("test_skip", "skip", "LOCKED shift: motion (t-3, t, t+3) on davis_test scenes"),
}


def open_split(name: str, final: bool = False, **kw):
    """Return a CachedTriplets for a registered split, enforcing the lock for locked ones."""
    folder, lock, _ = SPLITS[name]
    if lock:
        from .locked import open_locked
        root = open_locked(lock, final=final, purpose=f"evaluation on {name}")
        return CachedTriplets(root.name, root=root.parent, **kw)
    return CachedTriplets(folder, **kw)


def snu_triplet_lists(root: Path, modes=("hard", "extreme")) -> list[tuple[str, list[Path]]]:
    """Read the official lists; fix the folder name (lists say GOPRO_test, the zip has GOPRO_test_)."""
    out = []
    for mode in modes:
        for line in (root / f"test-{mode}.txt").read_text().splitlines():
            paths = []
            for p in line.split():
                rel = p[p.index("test/"):].replace("test/GOPRO_test/", "test/GOPRO_test_/")
                paths.append(root / rel)
            out.append((mode, paths))
    return out


class SnuFilmTriplets(Dataset):
    """Pass the root returned by src.locked.open_locked(); never construct it with a hard-coded path."""

    def __init__(self, locked_root: Path, modes=("hard", "extreme")):
        self.items = snu_triplet_lists(locked_root, modes)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        mode, paths = self.items[idx]
        f0, ft, f1 = (cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths)
        return {"i0": to_tensor(f0), "gt": to_tensor(ft), "i1": to_tensor(f1), "idx": idx, "mode": mode}
