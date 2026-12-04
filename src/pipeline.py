"""End-to-end system: bad-frame QC + repair + 2x frame generation with an uncertainty-based decision per frame.

    python -m src.pipeline input.mp4 output.mp4 [--max_side 1280] [--csv log.csv]     # any length, any resolution

For every frame of the input video:
  1. QC classifier (6-channel MobileNetV3-Small) labels the frame given the previous one, with a temperature-scaled
     confidence. If it is a HIGH-COST defect (frozen or glitch) with confidence >= the val-chosen threshold,
     the frame is AUTO-REPAIRED: replaced by an interpolation of its neighbours (previous kept frame, next frame).
     The repair spans a 2-frame gap (more motion), so if its own uncertainty is above tau_flag it is also FLAGGED.
     Other defects (blur, compression), or low confidence, are kept but FLAGGED for review.
  2. Between every pair of consecutive frames the student generates the middle frame (2x frame rate).
     Its uncertainty u (mean Laplace b) decides, with the two thresholds chosen on val:
       u <= tau_flag   -> insert;   tau_flag < u <= tau_reject -> insert + flag;
       u > tau_reject  -> do NOT insert a generated frame (a duplicate of the previous frame instead) + flag.
Every decision goes into a log (one row per output frame), so nothing is changed silently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .models.frame_qc import build_qc
from .models.student import load_student
from .qc_data import CLASSES, HIGH_COST, SIZE, to_input
from .utils import CKPT, RESULTS, ROOT, load_ckpt

DEFAULT_VFI = ROOT / "checkpoints" / "final_s0" / "best.pt"


class System:
    def __init__(self, vfi_ckpt=DEFAULT_VFI, device="cuda", policy=None):
        use_gpu = device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0
        self.dev = torch.device("cuda" if use_gpu else "cpu")         # no usable GPU -> CPU (slower, same results)
        self.vfi = load_student(vfi_ckpt, self.dev).half() if self.dev.type == "cuda" else load_student(vfi_ckpt, self.dev)
        self.taus = json.loads((RESULTS / "uncertainty_tau.json").read_text())
        cal_path = RESULTS / "qc" / "calibration.json"
        self.qc = None
        if cal_path.exists():
            self.cal = json.loads(cal_path.read_text())
            self.qc = build_qc(pretrained=False).to(self.dev)
            load_ckpt(CKPT / self.cal["model"] / "best.pt", self.qc, map_location=self.dev)
            self.qc.eval()
        self.router = None
        if policy is not None:
            from .adaptive import AdaptiveInterpolator, RoutingConfig
            config = RoutingConfig.load(policy) if isinstance(policy, (str, Path)) else policy
            self.router = AdaptiveInterpolator(self.interpolate, config)

    # ------------------------------------------------------------------ frame generation
    @torch.no_grad()
    def interpolate(self, f0: np.ndarray, f1: np.ndarray, details=False) -> dict:
        """f0, f1: HxWx3 uint8 RGB. Returns the middle frame, the uncertainty map and the decision."""
        t = lambda f: torch.from_numpy(f).permute(2, 0, 1)[None].to(self.dev).float().div(255)
        a, b = t(f0), t(f1)
        if self.dev.type == "cuda":
            a, b = a.half(), b.half()
        out = self.vfi(a, b)
        pred = out["pred"][0].float().clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        bmap = out["log_b"][0, 0].float().exp().cpu().numpy()
        u = float(bmap.mean())
        decision = "reject" if u > self.taus["tau_reject"] else ("flag" if u > self.taus["tau"] else "insert")
        result = {"frame": pred, "b": bmap, "u": u, "decision": decision}
        if details:
            result.update(flow=out["flow"][0].float().cpu().numpy(),
                          mask=out["mask"][0, 0].float().cpu().numpy())
        return result

    # ------------------------------------------------------------------ QC
    @staticmethod
    def qc_crops(prev, cur):
        """The exact crop/resize used by QC, shared with its explanation command."""
        h, w = cur.shape[:2]
        if min(h, w) >= SIZE:
            y, x = (h - SIZE) // 2, (w - SIZE) // 2
            return tuple(np.ascontiguousarray(f[y:y + SIZE, x:x + SIZE]) for f in (prev, cur))
        import cv2
        return cv2.resize(prev, (SIZE, SIZE)), cv2.resize(cur, (SIZE, SIZE))

    @torch.no_grad()
    def qc_label(self, prev: np.ndarray, cur: np.ndarray) -> tuple[str, float]:
        if self.qc is None:
            return "n/a", 0.0
        p, c = self.qc_crops(prev, cur)
        logits = self.qc(to_input(p, c)[None].to(self.dev)).float() / self.cal["temperature"]
        prob = F.softmax(logits, 1)[0]
        k = int(prob.argmax())
        return CLASSES[k], float(prob[k])

    # ------------------------------------------------------------------ whole video
    def process(self, frames: list[np.ndarray]) -> tuple[list[np.ndarray], list[dict]]:
        thr = self.cal["reject_conf_threshold"] if self.qc is not None else 1.0
        # 1. QC + repair of the input frames
        fixed, log = [frames[0]], [{"out_frame": 0, "src": "input 0", "qc": "first frame", "qc_conf": None, "action": "keep"}]
        qc_rows = [log[0]]
        for i in range(1, len(frames)):
            lab, conf = self.qc_label(fixed[-1], frames[i])
            row = {"src": f"input {i}", "qc": lab, "qc_conf": round(conf, 3)}
            if lab in [CLASSES[c] for c in HIGH_COST] and conf >= thr and i + 1 < len(frames):
                r = self.interpolate(fixed[-1], frames[i + 1])               # across a 2-frame gap: more motion
                uncertain = self.router is not None and self.router.config.veto_uncertain_repairs and r["decision"] != "insert"
                lacks_evidence = False
                if self.router is not None and self.router.config.repair_evidence_guard:
                    from .adaptive import repair_evidence, routing_signals
                    row.update(repair_evidence(r["frame"], frames[i], r["b"], size=SIZE))
                    if lab == "frozen":
                        # A repeat is directly observable; do not require a large replacement residual
                        # when motion itself is small. Compare raw inputs, before any earlier edits.
                        row["freeze_max_tile_change"] = routing_signals(frames[i - 1], frames[i], self.router.config.tiles)["max_tile_change"]
                        lacks_evidence = row["freeze_max_tile_change"] > self.router.config.freeze_match_threshold
                    else:
                        lacks_evidence = row["repair_evidence_ratio"] <= self.router.config.repair_residual_threshold
                if uncertain or lacks_evidence:
                    fixed.append(frames[i])
                    why = "repair uncertain" if uncertain else ("repeat not verified" if lab == "frozen" else "insufficient residual evidence")
                    row["action"] = f"kept, FLAGGED: proposed {lab} repair vetoed ({why}, u={r['u']:.4f})"
                else:
                    fixed.append(r["frame"])
                    row["action"] = f"auto-repaired ({lab}) by interpolation, u={r['u']:.4f}" + \
                        (", FLAGGED (repair uncertain)" if r["decision"] != "insert" else "")
            elif lab != "clean" or conf < thr:
                fixed.append(frames[i]); row["action"] = "kept, FLAGGED for review" + (" (low QC confidence)" if conf < thr else f" ({lab})")
            else:
                fixed.append(frames[i]); row["action"] = "keep"
            qc_rows.append(row)
        # 2. 2x frame generation with the uncertainty decision
        out, log = [], []
        for i in range(len(fixed)):
            out.append(fixed[i]); log.append({**qc_rows[i], "out_frame": len(out) - 1, "type": "original"})
            if i + 1 < len(fixed):
                r = self.router.interpolate(fixed[i], fixed[i + 1]) if self.router else self.interpolate(fixed[i], fixed[i + 1])
                if r["decision"] == "reject":
                    cause = "likely scene cut" if r.get("route") == "cut_hold" else "uncertainty too high"
                    out.append(fixed[i]); act = f"NOT inserted ({cause}): duplicate of previous, FLAGGED"
                else:
                    out.append(r["frame"]); act = "inserted" + (", FLAGGED for review" if r["decision"] == "flag" else "")
                log.append({"out_frame": len(out) - 1, "type": "generated", "src": f"between {i} and {i + 1}",
                            "u": round(r["u"], 5) if r["u"] is not None else None, "action": act,
                            **{k: r[k] for k in ("route", "reason", "global_change", "max_tile_change", "hist_distance", "neural_calls") if k in r}})
        return out, log


def read_video(path, max_side=1280, max_seconds=None):
    import cv2
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = reader.__next__()
    w, h = meta["size"]; fps = meta["fps"]
    s = min(1.0, max_side / max(w, h))
    nw, nh = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    frames = []
    for k, raw in enumerate(reader):
        if max_seconds and k >= max_seconds * fps:
            break
        f = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        frames.append(cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) if s < 1 else f.copy())
    return frames, fps


def write_video(path, frames, fps):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264", quality=8, macro_block_size=2)
    wr.send(None)
    for f in frames:
        wr.send(np.ascontiguousarray(f))
    wr.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--max_side", type=int, default=1280)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--vfi", default=str(DEFAULT_VFI))
    ap.add_argument("--policy", default=None, help="experimental routing config, e.g. configs/adaptive_cpu.json")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=None, help="CPU inference threads")
    a = ap.parse_args()
    if a.threads is not None:
        if a.threads < 1:
            ap.error("--threads must be positive")
        torch.set_num_threads(a.threads)
    frames, fps = read_video(a.inp, a.max_side)
    if not frames:
        ap.error("input video contains no decoded frames")
    sysm = System(a.vfi, device=a.device, policy=a.policy)
    out, log = sysm.process(frames)
    write_video(a.out, out, 2 * fps)
    if a.csv:
        import pandas as pd
        pd.DataFrame(log).to_csv(a.csv, index=False)
    acts = [r["action"] for r in log]
    print(f"{len(frames)} frames in -> {len(out)} out at {2 * fps:.2f} fps; "
          f"flagged {sum('FLAGGED' in x for x in acts)}, repaired {sum('repaired' in x for x in acts)}, "
          f"not inserted {sum('NOT inserted' in x for x in acts)}")
    print(f"Video saved: {Path(a.out).resolve()}")
    if a.csv:
        print(f"Decision log: {Path(a.csv).resolve()}")


if __name__ == "__main__":
    main()
