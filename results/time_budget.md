# GPU time budget (from results/timing_probe.json; limit 3 h)

Measured: 6.86 it/s for the base config (256² crops, batch 12, distillation), 8.43 it/s without distillation,
17.4 it/s with 128² crops. End-of-run evaluation (val + test_id, full frames, with LPIPS) is about 1 min per run.

| Block | Runs | Iterations | Estimated GPU time |
|---|---|---|---|
| Already used: env check, teacher test, baselines + teacher eval, motion analysis (Farnebäck + RAFT), k probe, timing probe, smoke test | – | – | ≈ 18 min |
| Ablations: base, L1, no-distill, crop128, no-aug × seeds 0/1/2 | 15 | 1,500 each | ≈ 55–60 min |
| Final student (best config, chosen on val) | 1 | 8,000 | ≈ 21 min |
| Efficiency: width 0.5 / 0.75 (seed 0, 1,500 it), FP16, pruning + 3 min fine-tune, latency | – | – | ≈ 15 min |
| Robustness, OOD, uncertainty, explainability | – | – | ≈ 15 min |
| QC classifier (CE vs focal + final) | – | – | ≈ 15 min |
| Final locked evaluations (skip + SNU-FILM, once) | – | – | ≈ 5 min |
| **Total** | | | **≈ 2.5 h** |

**What was cut and why**
- The draft config had 3,500 iterations per ablation run. At the measured speed that is about 9.5 min per run, or 140 min for 15 runs.
  Ablations were cut to **1,500 iterations** (about 3.6 min training + 1 min eval). Ablations are compared *relatively*
  under an identical budget. The final model gets the longer 8,000-iteration schedule.
- Batch size stays at 12 (only 2.15 GB VRAM). A bigger batch would not raise samples/s much, because the GPU is already busy
  (data wait is 0.1%).

## Update 2026-12-01 (Vimeo era)
- Actual GPU use up to the final-student run: about 2 h 15 min (Vimeo baselines, motion analysis, the 300-vs-1,500
  schedule check (FAIL), the LR check, 15 ablation runs).
- Approved cuts: final student 5,000 iterations (was 8,000); QC classifier one seed per loss.
- The team then allowed going past the 3 h guideline **where the results justify it**. Any extra GPU time is listed in this file, with the reason.

## Final tally (2026-12-02)
| Block | GPU time |
|---|---|
| DAVIS era: env check, probes, baselines, motion analysis, student-collapse diagnosis | ≈ 55 min |
| Vimeo baselines + motion analysis | ≈ 7 min |
| Schedule check (300-iteration runs) + LR check | ≈ 11 min |
| Ablations, 15 runs (incl. the 5 reused 1,500-iteration runs) | 53 min |
| Final student + width students + slim-head students | 55 min |
| QC classifier: 6 FP32 runs (+ 22 min lost to bf16 crashes) | 25 + 22 min |
| Efficiency study ×2 (incl. 2 × 3-min pruning fine-tunes) | ≈ 27 min |
| Uncertainty + robustness ×2, explainability | ≈ 13 min |
| Final evaluation (`scripts/final_eval.py`) | 27 min |
| **Total** | **≈ 5 h** |
Training minutes come from the run logs; evaluation blocks are wall-clock estimates from the job logs. Extra time beyond
the 3 h guideline was allowed by the team when results justified it.
