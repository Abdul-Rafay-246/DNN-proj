# CPU development findings

These are measured development experiments on this CPU. They do not replace natural-video validation or a frozen final test. The models are frozen; content seeds and timing repetitions are not training runs.

## Cost-aware midpoint generation

Source: `synthetic_cpu_final_s012/` (33 cases, content seeds 0/1/2, 3 timing repeats, 192x128, CPU with 4 threads).
- Existing policy: 21.15 ms/pair; adaptive policy: 19.22 ms/pair (9.1% lower in this run).
- Neural calls: 1.000 vs 0.818 per pair (18.2% skipped).
- All nine nonstatic/noncut conditions retain the original policy's emitted predictions; inspect by_condition.csv. The routing saves calls on static and cut fixtures.
- Global-only routing loses a small moving object; the tile guard preserves it. Classical flow beats the neural student on some synthetic fixtures.
- Uncertainty rejection hurts several stress conditions. Aggregate PSNR is inflated by exact static matches and a declared cut convention; use the per-condition table and Pareto plot.

## Source-frame preservation

Source: `clean_demo_final_guard/comparison.json` (the existing clean demo: 72 frames, 640x360, 12 FPS).
- Harmful source-frame edits: 5 -> 0.
- Whole-output MSE: 0.00016261 -> 0.00013338 (18.0% lower).
- Review rate on input frames: 61.1% -> 68.1%.
- This clip exposed the problem and helped design the guard. It is development evidence, not an untouched confirmation. Reference frames were independently H.264 encoded.

## New-seed corruption confirmation and the trade-off

Sources: `heldout_corrupt_seed20/`, `heldout_corrupt_seed21/`, `heldout_corrupt_seed22/`. Each is 24 frames at 320x180, 6 FPS, with 3 known corruptions. Motion speeds are 0.7, 1.1, 1.4. No tuning took place between these runs. These are held-out synthetic content fixtures, not a natural shifted benchmark.

| Policy | Harmful clean edits / clean frames | Improved defects / defects |
|---|---|---|
| adaptive | 0/63 | 3/9 |
| original | 3/63 | 6/9 |
| repair_veto_only | 0/63 | 3/9 |
| uncertainty_veto_only | 0/63 | 4/9 |

The guard reduces unwanted edits but loses genuine defect corrections at larger motion. The evidence does not support a claim of universal improvement or improved high-cost recall. Keep it opt-in.
The original uncertainty thresholds were calibrated for ordinary midpoint interpolation, not two-frame-gap repair. A separate repair calibration study on natural validation footage is needed.

## Explainability and negative diagnostics

`demo_explanation/` contains flow/blend/risk, QC Grad-CAM and tile sensitivity. Its negative deletion/random-control gap is retained. A map that looks plausible is not automatically faithful.
`glitch_explanation/` supplies a second example on a known corrupted input. The app exposes the same flow, blend mask, QC overlay and diagnostic.

## Next evidence required

Natural validation data is absent from this checkout. Prepare it, choose thresholds on validation only, freeze the config/checkpoints, and evaluate once on untouched video groups. Do not reset the original final marker or locks.
See [the course protocol](../../docs/COURSE_PROJECT.md) for the ranked requirements, historical 4x3 training study, optimization evidence, report outline and model card.

## Archived development history

Earlier synthetic runs, clean-demo guard iterations, the failed uniform residual guard,
its seed-10/11/12 corruption fixtures, and original setup/debug records are preserved
in [development_history.zip](../archive/development_history.zip), with their original
repository-relative paths and a SHA-256 manifest. The final routing/repair experiments
and the negative explanation diagnostics above remain unpacked.
