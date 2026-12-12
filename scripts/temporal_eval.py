"""Video-level check: 2x frame-rate conversion of whole clips, temporal consistency and end-to-end speed.

    python -m scripts.temporal_eval            # DAVIS val clips (development data, not a locked set)

Each clip is subsampled to its even frames; the system rebuilds the odd frames, so every generated frame has a
ground truth. Reported per method:
  psnr   mean PSNR of the generated frames
  te     temporal error: mean |(O_t - O_{t-1}) - (G_t - G_{t-1})| over ALL consecutive output pairs, in 0-255 grey
         levels. It is 0 when the output video changes from frame to frame exactly as the real video does;
         flicker, judder and frozen motion all increase it.
  te_gen the same, restricted to pairs that contain a generated frame.
End-to-end timing runs the deployed System.process (QC + repair + 2x generation + decisions, FP16 GPU) on every
clip and then encodes the result to H.264, with CUDA synchronisation, after a warm-up clip.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.teacher import RIFETeacher          # noqa: E402
from src.pipeline import System, write_video        # noqa: E402
from src.utils import RESULTS, ROOT                 # noqa: E402

DATA = ROOT / "data" / "processed" / "val"


def clips():
    frames = np.load(DATA / "frames.npy", mmap_mode="r")
    trip = np.load(DATA / "triplets.npy")
    names = json.loads((DATA / "seqs.json").read_text())["sequences"]
    starts = [0] + [k + 1 for k in range(len(trip) - 1) if trip[k + 1, 0] != trip[k, 0] + 1]
    ends = [k for k in starts[1:]] + [len(trip)]
    for name, s, e in zip(names, starts, ends):
        a, b = trip[s, 0], trip[e - 1, 2]
        yield name, np.asarray(frames[a:b + 1])


def psnr(x, y):
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def temporal_error(out, gt, gen_mask):
    te, te_gen = [], []
    for t in range(1, len(out)):
        d = np.abs((out[t].astype(np.float32) - out[t - 1]) - (gt[t].astype(np.float32) - gt[t - 1])).mean()
        te.append(d)
        if gen_mask[t] or gen_mask[t - 1]:
            te_gen.append(d)
    return float(np.mean(te)), float(np.mean(te_gen))


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    system = System(device="cuda")
    teacher = RIFETeacher().to(dev)
    t = lambda f: torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].to(dev).float().div(255)

    def teacher_mid(f0, f1):
        return teacher(t(f0), t(f1))["pred"][0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()

    methods = {
        "duplicate": lambda a, b: (a, None),
        "average": lambda a, b: (((a.astype(np.uint16) + b) // 2).astype(np.uint8), None),
        "teacher": lambda a, b: (teacher_mid(a, b), None),
        "student": lambda a, b: (lambda r: (r["frame"], r))(system.interpolate(a, b)),
    }
    per = {m: {"psnr": [], "te": [], "te_gen": [], "n_gen": 0} for m in methods}
    per["student_policy"] = {"psnr": [], "te": [], "te_gen": [], "n_gen": 0, "decisions": {"insert": 0, "flag": 0, "reject": 0}}
    timing = []
    data = list(clips())
    for name, gt in data:
        n = len(gt) if len(gt) % 2 == 1 else len(gt) - 1
        gt = gt[:n]
        inputs = gt[0::2]
        gen_mask = np.arange(n) % 2 == 1
        policy_out = list(gt)
        for m, fn in methods.items():
            out = list(gt)
            for k in range(len(inputs) - 1):
                mid, r = fn(inputs[k], inputs[k + 1])
                out[2 * k + 1] = mid
                per[m]["psnr"].append(psnr(mid, gt[2 * k + 1]))
                if m == "student":
                    per["student_policy"]["decisions"][r["decision"]] += 1
                    pol = inputs[k] if r["decision"] == "reject" else mid     # deployed rule: duplicate if rejected
                    policy_out[2 * k + 1] = pol
                    per["student_policy"]["psnr"].append(psnr(pol, gt[2 * k + 1]))
            te, te_gen = temporal_error(out, gt, gen_mask)
            per[m]["te"].append((te, n)); per[m]["te_gen"].append((te_gen, n)); per[m]["n_gen"] += len(inputs) - 1
        te, te_gen = temporal_error(policy_out, gt, gen_mask)
        per["student_policy"]["te"].append((te, n)); per["student_policy"]["te_gen"].append((te_gen, n))
        per["student_policy"]["n_gen"] += len(inputs) - 1
        print(name, gt.shape, {m: round(per[m]["te"][-1][0], 3) for m in per}, flush=True)

    # ---------------- end-to-end timing of the deployed system on the subsampled clips
    with tempfile.TemporaryDirectory() as tmp:
        warm = [np.ascontiguousarray(f) for f in data[0][1][0::2][:8]]
        system.process(warm)
        for name, gt in data:
            inputs = [np.ascontiguousarray(f) for f in gt[0::2]]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out, log = system.process(inputs)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            write_video(Path(tmp) / f"{name}.mp4", out, fps=24)
            t2 = time.perf_counter()
            timing.append({"clip": name, "in_frames": len(inputs), "out_frames": len(out),
                           "process_s": t1 - t0, "encode_s": t2 - t1})

    def wmean(pairs):
        return float(sum(v * w for v, w in pairs) / sum(w for _, w in pairs))
    summary = {m: {"psnr": float(np.mean(v["psnr"])), "te": wmean(v["te"]), "te_gen": wmean(v["te_gen"]),
                   "n_generated": v["n_gen"], **({"decisions": v["decisions"]} if "decisions" in v else {})}
               for m, v in per.items()}
    tin = sum(r["in_frames"] for r in timing); tout = sum(r["out_frames"] for r in timing)
    tp = sum(r["process_s"] for r in timing); te_ = sum(r["encode_s"] for r in timing)
    res = {"set": "DAVIS val (8 development clips, 854x480), even frames in, odd frames generated",
           "methods": summary,
           "end_to_end": {"device": torch.cuda.get_device_name(0), "resolution": "854x480", "in_frames": tin,
                          "out_frames": tout, "process_s": tp, "encode_s": te_,
                          "ms_per_input_frame_process": 1000 * tp / tin,
                          "output_fps_process": tout / tp, "output_fps_with_encode": tout / (tp + te_),
                          "per_clip": timing}}
    (RESULTS / "temporal_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "end_to_end"} | {"e2e": {k: v for k, v in res["end_to_end"].items() if k != "per_clip"}}, indent=1))


if __name__ == "__main__":
    main()
