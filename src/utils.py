"""Shared helpers: seeding, config loading, run bookkeeping, timing, checkpoints.

Reproducibility rules (graded by the course):
  * every run calls seed_everything(seed) before building data/model;
  * every run gets its own folder results/runs/<run_name>/ holding
      config.yaml      - the exact config used (after command-line overrides)
      run_info.json    - git hash, torch/CUDA versions, GPU name, start time
      metrics.json     - final numbers written by the training/eval script
  * nothing in RESULTS.md is typed by hand; it is read from these files.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]          # vfi_project/
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
CKPT = ROOT / "checkpoints"
DATA = ROOT / "data"


# --------------------------------------------------------------------------- seeding
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Fix python / numpy / torch (CPU+CUDA) seeds.

    deterministic=True also forces deterministic cuDNN kernels (slower). We keep
    cudnn.benchmark=True for training speed, so two runs with the same seed are
    *statistically* identical but not bit-identical; this is stated in the report.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own, but reproducible, numpy/random seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s + worker_id)
    random.seed(s + worker_id)


# --------------------------------------------------------------------------- config
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. A config may say `base: other.yaml` to inherit from another.

    overrides: ["train.lr=1e-4", "seed=1"] style strings (values parsed as YAML).
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / "configs" / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _deep_update(base, cfg)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


# --------------------------------------------------------------------------- run info
def git_hash() -> str:
    """Current commit hash, with '-dirty' if there are uncommitted changes."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                                        cwd=ROOT).decode().strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "no-git"


class Run:
    """One experiment's folder + bookkeeping.  Usage:

        run = Run("abl_loss_l1_s0", cfg)
        ...train...
        run.save_metrics({"val_psnr": 33.1})
    """

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = copy.deepcopy(cfg)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False), encoding="utf-8")
        info = {
            "run": name,
            "started": datetime.now().isoformat(timespec="seconds"),
            "git": git_hash(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "os": platform.platform(),
        }
        (self.dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        self.log_path = self.dir / "log.txt"

    def log(self, msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_metrics(self, metrics: dict, fname: str = "metrics.json") -> None:
        path = self.dir / fname
        old = json.loads(path.read_text()) if path.exists() else {}
        old.update(metrics)
        path.write_text(json.dumps(old, indent=2), encoding="utf-8")

    def done(self) -> bool:
        """True if this run already finished (used by run_all.py to resume)."""
        p = self.dir / "metrics.json"
        return p.exists() and json.loads(p.read_text()).get("finished", False)


# --------------------------------------------------------------------------- timing
@contextmanager
def cuda_timer(store: list):
    """Append elapsed milliseconds to `store`, synchronising CUDA so the time is real."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    store.append((time.perf_counter() - t0) * 1000)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- checkpoints
def save_ckpt(path: Path, model, optimizer=None, scaler=None, step: int = 0, extra: dict | None = None) -> None:
    """Atomic save (write tmp then rename) so a crash never leaves a broken checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "step": step, "extra": extra or {}}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path: Path, model, optimizer=None, scaler=None, map_location="cpu") -> int:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    return state.get("step", 0)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
