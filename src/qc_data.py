"""Bad-frame QC data: synthesise the 5 classes from real consecutive frames (Vimeo triplets: im1 = previous, im2 = current).

Classes (index: name)
  0 clean        current frame unchanged
  1 frozen       current = previous frame (exact copy, or a near-duplicate: + tiny noise / light JPEG)     HIGH-COST
  2 blur         TRAIN/VAL/TEST_ID: Gaussian blur, sigma 1.5-4.   SHIFT: motion-blur line kernels (never seen in training)
  3 compression  TRAIN/VAL/TEST_ID: JPEG quality 5-20.            SHIFT: real ffmpeg H.264 / H.265 low-bitrate re-encodes
  4 glitch       random block corruption, channel shift, or tearing (a horizontal band shifted sideways)    HIGH-COST
Model input (6 channels, 224x224): the current frame + |current - previous|. The difference makes "frozen" visible
(all zeros) and helps with glitches. Corruptions are applied to the 224x224 crop at NATIVE resolution: resizing a frame
down first would hide blur and compression artefacts.
The shift set ("shift" mode) uses SNU-FILM content (locked; built only in the final pass) with the different
blur/compression generators above; clean / frozen / glitch are generated as in training, so the shift there is the content.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["clean", "frozen", "blur", "compression", "glitch"]
HIGH_COST = [1, 4]                     # frozen, glitch: these get auto-repaired, so missing them is expensive
SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


# ------------------------------------------------------------------ corruptions (uint8 HxWx3 RGB in, uint8 out)
def gaussian_blur(x, rng):
    return cv2.GaussianBlur(x, (0, 0), rng.uniform(1.5, 4.0))


def motion_blur(x, rng):
    """SHIFT only: a straight-line kernel (camera shake / fast motion), length 9-21 px, random angle."""
    k = int(rng.integers(9, 22)); ker = np.zeros((k, k), np.float32); ker[k // 2] = 1
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1), (k, k))
    return cv2.filter2D(x, -1, ker / max(ker.sum(), 1e-6))


def jpeg(x, rng, q=None):
    q = int(q or rng.integers(5, 21))
    return cv2.imdecode(cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)[..., ::-1]


def ffmpeg_reencode(frames: list[np.ndarray], rng) -> list[np.ndarray]:
    """SHIFT only: encode the frames as a short video with H.264 or H.265 at a very low quality and decode them back.
    Unlike per-frame JPEG this gives real video-codec artefacts (blocking + motion-compensated smearing)."""
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    codec, crf = (("libx264", int(rng.integers(42, 52))) if rng.random() < 0.5 else ("libx265", int(rng.integers(38, 48))))
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for i, f in enumerate(frames):
            cv2.imwrite(str(d / f"{i:03d}.png"), f[..., ::-1])
        enc = [exe, "-loglevel", "error", "-y", "-framerate", "30", "-i", str(d / "%03d.png"), "-c:v", codec,
               "-crf", str(crf), "-pix_fmt", "yuv420p", str(d / "v.mp4")]
        subprocess.run(enc, check=True)
        subprocess.run([exe, "-loglevel", "error", "-y", "-i", str(d / "v.mp4"), str(d / "o%03d.png")], check=True)
        out = [cv2.imread(str(d / f"o{i + 1:03d}.png"))[..., ::-1] for i in range(len(frames))]
    return [o[:h, :w].copy() for o in out]


def glitch(x, rng):
    x = x.copy(); h, w = x.shape[:2]
    kind = rng.integers(0, 3)
    if kind == 0:                                     # block corruption: random blocks of noise / colour / copies
        for _ in range(int(rng.integers(3, 12))):
            bh, bw = int(rng.integers(8, h // 3)), int(rng.integers(8, w // 3))
            y, xx = int(rng.integers(0, h - bh)), int(rng.integers(0, w - bw))
            r = rng.random()
            if r < 0.33:
                x[y:y + bh, xx:xx + bw] = rng.integers(0, 256, (bh, bw, 3))
            elif r < 0.66:
                x[y:y + bh, xx:xx + bw] = rng.integers(0, 256, 3)
            else:
                y2, x2 = int(rng.integers(0, h - bh)), int(rng.integers(0, w - bw))
                x[y:y + bh, xx:xx + bw] = x[y2:y2 + bh, x2:x2 + bw]
    elif kind == 1:                                   # channel shift: one colour channel displaced
        c, dx, dy = int(rng.integers(0, 3)), int(rng.integers(4, 16)) * rng.choice([-1, 1]), int(rng.integers(-6, 7))
        x[..., c] = np.roll(np.roll(x[..., c], dx, axis=1), dy, axis=0)
    else:                                             # tearing: horizontal bands shifted sideways
        for _ in range(int(rng.integers(1, 4))):
            y, bh = int(rng.integers(0, h - 8)), int(rng.integers(6, h // 4))
            x[y:y + bh] = np.roll(x[y:y + bh], int(rng.integers(10, w // 3)) * rng.choice([-1, 1]), axis=1)
    return x


def make_sample(prev, cur, label, rng, mode="train"):
    """prev, cur: uint8 crops. Returns (prev, cur) after the corruption for `label`."""
    if label == 1:
        cur = prev.copy()
        r = rng.random()
        if r < 0.33:
            cur = np.clip(cur.astype(np.int16) + rng.integers(-2, 3, cur.shape), 0, 255).astype(np.uint8)
        elif r < 0.66:
            cur = jpeg(cur, rng, q=int(rng.integers(85, 96)))
    elif label == 2:
        cur = motion_blur(cur, rng) if mode == "shift" else gaussian_blur(cur, rng)
    elif label == 3 and mode != "shift":
        cur = jpeg(cur, rng)
    elif label == 4:
        cur = glitch(cur, rng)
    return prev, cur


def to_input(prev, cur) -> torch.Tensor:
    """6x224x224 float: ImageNet-normalised current frame + |cur - prev| scaled by the same std."""
    c = cur.astype(np.float32) / 255; p = prev.astype(np.float32) / 255
    x = np.concatenate([(c - MEAN) / STD, np.abs(c - p) / STD], axis=2).astype(np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)


class QCSynth(Dataset):
    """On-the-fly samples from a CachedTriplets split. Balanced classes. `fixed=True` gives a deterministic set
    (sample i always uses seed base_seed + i), used for val / test_id so every model sees exactly the same images."""

    def __init__(self, triplets, n: int, fixed: bool = False, base_seed: int = 0, mode: str = "train"):
        self.t, self.n, self.fixed, self.base_seed, self.mode = triplets, n, fixed, base_seed, mode

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.base_seed + i if self.fixed else None)
        a, b, _ = self.t.triplets[int(rng.integers(0, len(self.t.triplets)))]
        prev, cur = np.asarray(self.t.frames[a]), np.asarray(self.t.frames[b])
        h, w = cur.shape[:2]
        y, x = int(rng.integers(0, h - SIZE + 1)), int(rng.integers(0, w - SIZE + 1))
        prev, cur = prev[y:y + SIZE, x:x + SIZE], cur[y:y + SIZE, x:x + SIZE]
        if not self.fixed and rng.random() < 0.5:                       # train-time flip (both frames)
            prev, cur = prev[:, ::-1].copy(), cur[:, ::-1].copy()
        label = i % len(CLASSES) if self.fixed else int(rng.integers(0, len(CLASSES)))
        prev, cur = make_sample(prev, cur, label, rng, self.mode)
        return to_input(prev, cur), label
