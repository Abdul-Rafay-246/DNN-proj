"""THE single final evaluation (run once, at the very end, after every design choice is frozen).

    python scripts/final_eval.py

It refuses to run if results/final/DONE.json exists. Every locked-set access is logged by src/locked.py in
results/final_eval_log.txt. Nothing here feeds back into any choice: thresholds (tau), temperature and the
model choice were all fixed on val beforehand.

Steps (each a separate process, in this order; outputs in results/eval/, results/uncertainty/, results/explain/,
results/qc/, results/robustness_vimeo_test.json):
  1. Vimeo test_id: baselines, teacher, the final student and every efficiency variant (for the test_id Pareto).
  2. LOCKED shift sets (--final): SNU-FILM Hard+Extreme, DAVIS test_id (12 clips), skip-frame set (k=3):
     baselines, teacher, final student, and the deployment candidate slim w0.75.
  3. Context only (not a clean test; used in development): DAVIS dev78 = DAVIS train + val, final student + baselines.
  4. Uncertainty / decision policy with the frozen val thresholds: test_id and the three locked sets.
  5. Robustness stress tests on test_id.
  6. Failure-case mining on test_id and the three locked sets.
  7. QC classifier: test_id + the shifted corruption set (SNU-FILM content, unseen corruptions).
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import git_hash  # noqa: E402

OUT = ROOT / "results" / "final"
CK = "checkpoints"
STUDENT = f"student:{CK}/final_s0/best.pt"
VARIANTS = [f"student:{CK}/{r}/best.pt" for r in ("final_w075_s0", "final_w05_s0", "final_slim_w10_s0",
                                                  "final_slim_w075_s0", "final_slim_w05_s0")]
DEPLOY = f"student:{CK}/final_slim_w075_s0/best.pt"
LOCKED = ["snu", "davis_test", "skip"]

STEPS = [
    ("test_id: all models", ["-m", "src.evaluate", "--splits", "vimeo_test", "--methods", STUDENT, *VARIANTS]),
    ("locked shift sets", ["-m", "src.evaluate", "--final", "--splits", *LOCKED,
                           "--methods", "duplicate", "average", "teacher", STUDENT, DEPLOY]),
    ("DAVIS dev78 (context only)", ["-m", "src.evaluate", "--splits", "davis_train", "davis_val",
                                    "--methods", "duplicate", "average", "teacher", STUDENT]),
    *[(f"uncertainty {s}", ["-m", "src.uncertainty_eval", "--split", s] + (["--final"] if s in LOCKED else []))
      for s in ["vimeo_test", *LOCKED]],
    ("robustness test_id", ["-m", "src.robustness", "--split", "vimeo_test"]),
    *[(f"failure cases {s}", ["-m", "src.explain", "--split", s] + (["--final"] if s in LOCKED else []))
      for s in ["vimeo_test", *LOCKED]],
    ("QC classifier final", ["-m", "src.qc_eval", "--final"]),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    done = OUT / "DONE.json"
    if done.exists():
        sys.exit(f"The final evaluation already ran ({done.read_text()}). It is run ONCE; refusing to run again.")
    log = {"started": datetime.now().isoformat(timespec="seconds"), "git": git_hash(), "steps": []}
    for name, args in STEPS:
        t0 = time.time()
        print(f"=== {name}", flush=True)
        r = subprocess.run([sys.executable, *args], cwd=ROOT)
        log["steps"].append({"step": name, "args": args, "exit": r.returncode, "minutes": round((time.time() - t0) / 60, 2)})
        (OUT / "progress.json").write_text(json.dumps(log, indent=2))
        if r.returncode:
            sys.exit(f"step '{name}' failed; fix it and re-run ONLY that step by hand (the locked-set log shows what ran).")
    log["finished"] = datetime.now().isoformat(timespec="seconds")
    done.write_text(json.dumps(log, indent=2))
    print("final evaluation complete", flush=True)


if __name__ == "__main__":
    main()
