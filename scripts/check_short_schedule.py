"""Can ablation runs be cut to ~300 iterations without changing the ranking? (One quick check, on VAL only.)

    python scripts/check_short_schedule.py            # 5 ablation configs x seed 0 at 300 and at 1500 iterations

Idea: the student starts from the teacher's weights, so it may need far fewer fine-tuning steps to show which design
choice is better. We train every ablation config at SHORT = 300 and at the previously planned REF = 1500 iterations
(seed 0, same data) and compare the val PSNR ranking.
Decision rule, written BEFORE running:
  * PASS if (a) the best config is the same, (b) Spearman rho between the two rankings >= 0.8, and
    (c) every pairwise difference > 0.10 dB at REF has the same sign at SHORT;
  * otherwise FAIL, and we propose a different cut.
Output: results/schedule_check.json and .md

RESULT (2026-12-01): FAIL (rho 0.00, different best config, 3 sign flips). Ablations therefore stay at 1,500 iterations.
The run folders were renamed afterwards: the 300-iteration runs became sched300_<cfg>_s0, and the 1,500-iteration runs
(identical to run_all.py's seed-0 runs) became <name>_s0 and are reused as the seed-0 ablation runs.
"""
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CFGS = ["student_base", "abl_loss_l1", "abl_no_distill", "abl_crop128", "abl_no_aug"]
SHORT, REF = 300, 1500


def run(cfg, iters, name):
    p = ROOT / "results" / "runs" / name / "metrics.json"
    if not (p.exists() and '"finished": true' in p.read_text()):
        r = subprocess.run([sys.executable, "-m", "src.train_vfi", "--config", cfg + ".yaml", "--name", name,
                            "--set", "seed=0", f"train.iters={iters}", f"train.val_every={iters // 3}",
                            f"train.ckpt_every={iters // 3}"], cwd=ROOT)
        if r.returncode:
            sys.exit(f"{name} failed")
    return json.loads(p.read_text())["val_psnr"]


def main():
    res = {}
    for cfg in CFGS:
        # short run uses the same name run_all.py would give the seed-0 ablation run, so it is reused (not repeated)
        short_name = f"{cfg.replace('student_', '')}_s0"
        res[cfg] = {"short": run(cfg, SHORT, short_name), "ref": run(cfg, REF, f"sched{REF}_{cfg}_s0")}
    s, r = [res[c]["short"] for c in CFGS], [res[c]["ref"] for c in CFGS]
    rho = spearmanr(s, r).correlation
    best_same = CFGS[s.index(max(s))] == CFGS[r.index(max(r))]
    flips = [(a, b) for a, b in combinations(CFGS, 2)
             if abs(res[a]["ref"] - res[b]["ref"]) > 0.10 and
             (res[a]["ref"] - res[b]["ref"]) * (res[a]["short"] - res[b]["short"]) < 0]
    ok = best_same and rho >= 0.8 and not flips
    out = {"short_iters": SHORT, "ref_iters": REF, "val_psnr": res, "spearman_rho": rho,
           "best_same": best_same, "sign_flips_over_0.10dB": flips, "verdict": "PASS" if ok else "FAIL"}
    (ROOT / "results" / "schedule_check.json").write_text(json.dumps(out, indent=2))
    lines = [f"| Config | val PSNR @ {SHORT} | val PSNR @ {REF} |", "|---|---|---|"]
    lines += [f"| {c} | {res[c]['short']:.2f} | {res[c]['ref']:.2f} |" for c in CFGS]
    lines += ["", f"Spearman rho = {rho:.2f}; same best config: {best_same}; sign flips (>0.10 dB at {REF}): {flips}",
              f"**Verdict: {out['verdict']}**"]
    (ROOT / "results" / "schedule_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
