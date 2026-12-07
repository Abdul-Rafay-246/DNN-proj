# Frames dashboard

Upload a video, get the improved video back (2× frame rate, frozen/glitched frames repaired, every
decision logged), plus the training and testing data stats from `results/`.

## Run

From the repository root (the `venv` from the main README must exist):

```powershell
.\venv\Scripts\python dashboard\server.py
```

Open http://127.0.0.1:8000. The model runs on the GPU when CUDA is available, otherwise on the CPU.

## Rebuild the frontend after editing it

The built app lives in `dashboard/web/dist` and is served by the Python server.

```powershell
cd dashboard\web
npm install
npm run build
```

For live reload while editing, keep the Python server running and use `npm run dev`
(http://localhost:5173, which proxies `/api` to port 8000).

## Layout

| Path | Purpose |
|---|---|
| `server.py` | FastAPI: `/api/stats`, `/api/jobs` (upload + progress), result videos and CSV, static app |
| `web/src/components/LiveOrb.tsx` | WebGL orb used by the preloader and the processing panel |
| `web/src/components/InkwellScrollComic.tsx` | Scroll comic intro (project text; scroll continues into the dashboard) |
| `web/src/components/Studio.tsx` | Upload, options, progress, before/after, per-frame decision strip and log |
| `web/src/components/DataStats.tsx` | Dataset splits, motion, training curves, test PSNR, QC recall, uncertainty |

Uploaded clips and results are written to `videos/dashboard_jobs/` (ignored by git). Finished jobs are
cleaned up automatically: the newest 20 are kept, none older than 24 hours. Uploads are limited to 500 MB.
Job status lives in memory, so restarting the server forgets past results.
The comic's illustrations load from `kedhar-components.pages.dev`, so the intro needs internet access.
