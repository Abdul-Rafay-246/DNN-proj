"""Run the experiment stages in order. Resumable: finished runs (metrics.json has finished=True) are skipped,
and an interrupted run continues from checkpoints/<name>/last.pt.

    python scripts/run_all.py ablations      # 5 configs x seeds 0,1,2 = 15 runs
    python scripts/run_all.py final          # final student (config chosen on VAL after the ablations)

Seeds are the OUTER loop, so after the first 5 runs we already have one complete seed of every ablation.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import Run, RUNS, load_config  # noqa: E402

STAGES = {
    "ablations": [(cfg, s) for s in (0, 1, 2) for cfg in
                  ("student_base", "abl_loss_l1", "abl_no_distill", "abl_crop128", "abl_no_aug")],
    "final": [("student_final", 0)],
    "widths": [("final_w075", 0), ("final_w05", 0)],     # efficiency study: pruned widths, final schedule
    "slim": [("final_slim_w10", 0), ("final_slim_w075", 0), ("final_slim_w05", 0)],   # efficiency: slim head
    "qc": [(c, s) for s in (0, 1, 2) for c in ("qc_ce", "qc_focal")],      # QC classifier: CE vs focal, 3 seeds
}


def finished(name: str) -> bool:
    p = RUNS / name / "metrics.json"
    return p.exists() and '"finished": true' in p.read_text()


def main(stage: str):
    t0 = time.time()
    for cfg_name, seed in STAGES[stage]:
        name = f"{load_config(cfg_name + '.yaml')['name']}_s{seed}"
        if finished(name):
            print(f"skip {name} (finished)", flush=True)
            continue
        print(f"=== {name} ({(time.time() - t0) / 60:.1f} min into stage)", flush=True)
        module = "src.train_qc" if stage == "qc" else "src.train_vfi"
        r = subprocess.run([sys.executable, "-m", module, "--config", cfg_name + ".yaml",
                            "--name", name, "--set", f"seed={seed}"], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"run {name} failed (exit {r.returncode}); fix and re-run - finished runs are skipped")
    print(f"stage {stage} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ablations")
