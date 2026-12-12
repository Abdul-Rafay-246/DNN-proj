"""Frames dashboard: upload a video, get the improved (2x frame rate, repaired) video back.

    python dashboard/server.py            -> http://127.0.0.1:8000

Serves the built React app from dashboard/web/dist and a small JSON API:
  GET  /api/stats                  training / testing data and evaluation stats, read from results/
  POST /api/jobs                   multipart upload (file, model, max_side, max_seconds) -> {"id": ...}
  GET  /api/jobs/{id}              status, progress, summary and the per-frame decision log
  GET  /api/jobs/{id}/input.mp4    the decoded input (re-encoded H.264 so every browser can play it)
  GET  /api/jobs/{id}/output.mp4   the improved video
  GET  /api/jobs/{id}/decisions.csv
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

RESULTS = ROOT / "results"
JOBS_DIR = ROOT / "videos" / "dashboard_jobs"
DIST = Path(__file__).resolve().parent / "web" / "dist"
MODELS = {
    "full": ROOT / "checkpoints" / "final_s0" / "best.pt",
    "slim": ROOT / "checkpoints" / "final_slim_w075_s0" / "best.pt",
}

app = FastAPI(title="Frames dashboard")

# ---------------------------------------------------------------------------- stats


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _csv_means(p: Path) -> dict | None:
    if not p.exists():
        return None
    cols: dict[str, list[float]] = {}
    with p.open() as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k == "idx" or v in ("", None):
                    continue
                try:
                    cols.setdefault(k, []).append(float(v))
                except ValueError:
                    pass
    return {k: round(mean(v), 4) for k, v in cols.items() if v} | {"n": max((len(v) for v in cols.values()), default=0)}


def _training_curve(run: str) -> dict:
    log = RESULTS / "runs" / run / "log.txt"
    loss, recon, val = [], [], []
    if log.exists():
        for line in log.read_text().splitlines():
            m = re.search(r"it (\d+)/\d+ loss (-?[\d.]+) \{'recon': ([\d.e-]+)", line)
            if m:
                it = int(m.group(1))
                loss.append([it, float(m.group(2))])
                recon.append([it, float(m.group(3))])
            m = re.search(r"it (\d+): val\(128\) PSNR ([\d.]+)", line)
            if m:
                val.append([int(m.group(1)), float(m.group(2))])
    return {"loss": loss, "recon_l1": recon, "val_psnr": val}


def build_stats() -> dict:
    da = _read_json(RESULTS / "data_analysis.json") or {}
    split_meta = {
        "vimeo_train": ("Vimeo-90K train", "train"),
        "vimeo_val": ("Vimeo-90K validation", "val"),
        "vimeo_test": ("Vimeo-90K test", "test"),
        "davis_dev78": ("DAVIS dev (context)", "context"),
        "davis_test": ("DAVIS held-out", "shift"),
        "skip_k3": ("Skip-frame k=3", "shift"),
        "snu_easy": ("SNU-FILM easy", "shift"),
        "snu_medium": ("SNU-FILM medium", "shift"),
        "snu_hard": ("SNU-FILM hard", "shift"),
        "snu_extreme": ("SNU-FILM extreme", "shift"),
    }
    splits = []
    for key, (label, role) in split_meta.items():
        d = da.get(key)
        if not d:
            continue
        splits.append({
            "key": key, "label": label, "role": role,
            "triplets": d.get("n_triplets_total"),
            "resolutions": d.get("resolutions", []),
            "motion_median_px": round(d.get("motion_px", {}).get("median", 0), 2),
            "motion_p90_px": round(d.get("motion_px", {}).get("p90", 0), 2),
            "brightness_mean": round(d.get("brightness_mean", 0), 1),
        })

    metrics = _read_json(RESULTS / "runs" / "final_s0" / "metrics.json") or {}
    cfg_text = (RESULTS / "runs" / "final_s0" / "config.yaml")
    config = {}
    try:
        import yaml
        config = yaml.safe_load(cfg_text.read_text())
    except Exception:
        pass
    subset = RESULTS / "data_checks" / "vimeo_train_subset_ids.txt"
    pool = sum(1 for _ in subset.open()) if subset.exists() else None

    eval_splits = {"vimeo_test": "Vimeo test", "davis_test": "DAVIS held-out", "snu": "SNU-FILM", "skip": "Skip-frame"}
    methods = {"duplicate": "Duplicate", "average": "Blend average", "teacher": "RIFE teacher",
               "student_final_s0": "Our student"}
    test = []
    for sk, sl in eval_splits.items():
        row = {"key": sk, "label": sl, "methods": {}}
        for mk, ml in methods.items():
            m = _csv_means(RESULTS / "eval" / f"{mk}__{sk}.csv")
            if m:
                row["methods"][mk] = {"label": ml, **m}
        if row["methods"]:
            test.append(row)

    qc = _read_json(RESULTS / "qc" / "qc_results_final.json") or {}
    qc_out = {k: {"acc": qc[k].get("acc"), "macro_f1": qc[k].get("macro_f1"),
                  "recall_per_class": qc[k].get("recall_per_class")}
              for k in ("val", "test_id", "shift_snu") if isinstance(qc.get(k), dict)}
    unc = {k: _read_json(RESULTS / "uncertainty" / f"{k}.json") for k in ("vimeo_test", "davis_test", "snu", "skip")}
    unc_out = {k: {"n": v.get("n"), "spearman_u_vs_mae": v.get("spearman_u_vs_mae")} for k, v in unc.items() if v}

    return {
        "splits": splits,
        "training": {
            "run": "final_s0",
            "train_triplets_used": 14219,
            "train_pool_ids": pool,
            "crop": config.get("data", {}).get("crop"),
            "iters": config.get("train", {}).get("iters"),
            "batch": config.get("train", {}).get("batch"),
            "lr": config.get("train", {}).get("lr"),
            "loss": config.get("loss"),
            "params_M": round(metrics.get("params_M", 0), 2),
            "train_minutes": round(metrics.get("train_minutes", 0), 1),
            "peak_vram_gb": round(metrics.get("peak_vram_gb", 0), 2),
            "val_psnr": round(metrics.get("val_psnr", 0), 2),
            "val_ssim": round(metrics.get("val_ssim", 0), 4),
            "val_lpips": round(metrics.get("val_lpips", 0), 4),
            "curve": _training_curve("final_s0"),
        },
        "test": test,
        "qc": qc_out,
        "uncertainty": unc_out,
        "thresholds": _read_json(RESULTS / "uncertainty_tau.json"),
    }


_STATS = None


@app.get("/api/stats")
def stats():
    global _STATS
    if _STATS is None:
        _STATS = build_stats()
    return _STATS


# ---------------------------------------------------------------------------- jobs

JOBS: dict[str, dict] = {}
GPU_LOCK = threading.Lock()
_SYSTEMS: dict[str, object] = {}

MAX_UPLOAD_MB = 500          # bigger files are refused before they fill the disk
KEEP_JOBS = 20               # job folders kept on disk (newest first)
KEEP_HOURS = 24              # and none older than this
UNREADABLE = "Couldn't read that file as a video. Try an MP4, MOV, MKV, WebM or AVI file."


class UserError(Exception):
    """A problem with the upload; its message is safe to show on the page."""


def cleanup_jobs():
    """Delete finished job folders beyond the newest KEEP_JOBS or older than KEEP_HOURS. Running jobs are kept."""
    if not JOBS_DIR.exists():
        return
    active = {k for k, j in JOBS.items() if j["status"] not in ("done", "error")}
    dirs = sorted((p for p in JOBS_DIR.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    cutoff = time.time() - KEEP_HOURS * 3600
    for i, p in enumerate(dirs):
        if p.name in active or (i < KEEP_JOBS and p.stat().st_mtime >= cutoff):
            continue
        shutil.rmtree(p, ignore_errors=True)
        JOBS.pop(p.name, None)


def _system(model: str):
    if model not in _SYSTEMS:
        from src.pipeline import System
        _SYSTEMS[model] = System(MODELS[model], device="cuda")
    return _SYSTEMS[model]


def _run(job_id: str):
    job = JOBS[job_id]
    d = JOBS_DIR / job_id
    try:
        from src.pipeline import read_video, write_video
        job.update(status="reading", message="Reading the frames")
        try:
            frames, fps = read_video(d / job["src_name"], max_side=job["max_side"], max_seconds=job["max_seconds"])
        except Exception as e:
            raise UserError(UNREADABLE) from e
        if len(frames) < 2:
            raise UserError("The video has fewer than two frames that could be decoded. Try a longer clip.")
        h, w = frames[0].shape[:2]
        job.update(n_in=len(frames), fps_in=fps, size=[w, h])
        write_video(d / "input.mp4", frames, fps)
        with GPU_LOCK:
            job.update(status="loading", message="Waking the model")
            sysm = _system(job["model"])
            total = max(1, 2 * (len(frames) - 1))
            done = {"n": 0}
            orig_interp, orig_qc = sysm.interpolate, sysm.qc_label

            def tick():
                done["n"] += 1
                job["progress"] = min(0.97, done["n"] / total)

            def interp(*a, **k):
                r = orig_interp(*a, **k)
                tick()
                return r

            def qc(*a, **k):
                r = orig_qc(*a, **k)
                tick()
                return r

            sysm.interpolate, sysm.qc_label = interp, qc
            job.update(status="processing", message="Checking and generating frames")
            t0 = time.time()
            try:
                out, log = sysm.process(frames)
            finally:
                del sysm.interpolate, sysm.qc_label
            seconds = time.time() - t0
        job.update(status="writing", message="Inking the output", progress=0.98)
        write_video(d / "output.mp4", out, 2 * fps)
        keys = sorted({k for r in log for k in r}, key=lambda k: ["out_frame", "type", "src", "qc", "qc_conf", "u", "action"].index(k) if k in ["out_frame", "type", "src", "qc", "qc_conf", "u", "action"] else 99)
        with (d / "decisions.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(log)
        acts = [str(r.get("action", "")) for r in log]
        job.update(
            status="done", progress=1.0, message="Done",
            n_out=len(out), fps_out=2 * fps, seconds=round(seconds, 2),
            summary={
                "repaired": sum("repaired" in a for a in acts),
                "flagged": sum("FLAGGED" in a for a in acts),
                "not_inserted": sum("NOT inserted" in a for a in acts),
                "inserted": sum(r.get("type") == "generated" and "NOT inserted" not in str(r.get("action")) for r in log),
            },
            log=[{k: r.get(k) for k in ("out_frame", "type", "src", "qc", "qc_conf", "u", "action")} for r in log],
        )
    except UserError as e:  # a problem with the upload: say what to do, without internals
        traceback.print_exc()
        job.update(status="error", message=str(e))
    except Exception as e:  # report in the server log, never leak paths or tracebacks to the page
        traceback.print_exc()
        oom = "out of memory" in str(e).lower()
        job.update(status="error", message=(
            "Ran out of memory. Try a smaller size (480px) or fewer seconds." if oom else
            "Something went wrong while processing. Check the server console for details."))


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), model: str = Form("full"),
                     max_side: int = Form(640), max_seconds: float = Form(10)):
    if model not in MODELS:
        raise HTTPException(400, "model must be 'full' or 'slim'")
    max_side = int(min(max(max_side, 160), 1920))
    max_seconds = float(min(max(max_seconds, 1), 60))
    cleanup_jobs()
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "input.mp4").suffix.lower() or ".mp4"
    src_name = "source" + re.sub(r"[^.a-z0-9]", "", suffix)[:6]
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with (d / src_name).open("wb") as f:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                break
            f.write(chunk)
    if size > limit:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(413, f"That file is over {MAX_UPLOAD_MB} MB. Trim it to a shorter clip first.")
    if size == 0:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "That file is empty.")
    JOBS[job_id] = {"id": job_id, "name": file.filename, "model": model, "max_side": max_side,
                    "max_seconds": max_seconds, "src_name": src_name, "status": "queued",
                    "message": "Waiting for the model", "progress": 0.0}
    threading.Thread(target=_run, args=(job_id,), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return JSONResponse({k: v for k, v in job.items() if k != "src_name"})


def _job_file(job_id: str, name: str, media: str):
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    p = JOBS_DIR / job_id / name
    if not p.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(p, media_type=media, filename=f"{Path(JOBS[job_id]['name'] or 'video').stem}_{name}")


@app.get("/api/jobs/{job_id}/input.mp4")
def job_input(job_id: str):
    return _job_file(job_id, "input.mp4", "video/mp4")


@app.get("/api/jobs/{job_id}/output.mp4")
def job_output(job_id: str):
    return _job_file(job_id, "output.mp4", "video/mp4")


@app.get("/api/jobs/{job_id}/decisions.csv")
def job_csv(job_id: str):
    return _job_file(job_id, "decisions.csv", "text/csv")


@app.middleware("http")
async def no_stale_html(request, call_next):
    """Hashed assets may be cached; the page itself and the API must always be fresh."""
    resp = await call_next(request)
    if not request.url.path.startswith("/assets/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if not DIST.exists():
        print("Frontend not built yet: cd dashboard/web && npm install && npm run build")
    cleanup_jobs()
    print(f"Frame Gap dashboard -> http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port)
