# Notes for the viva

For each component: what it is, why we chose it, what the alternative was. Plain language.

## Environment
- **GPU:** RTX 5060 Laptop GPU, 8 GB, compute capability sm_120 (Blackwell). PyTorch only runs on it when
  built with CUDA 12.8 or newer, so we use `torch 2.11.0+cu128`. Older builds say CUDA is available
  but crash on the first real operation. That is why `check_env.py` runs a real conv forward+backward.
- **Mixed precision = bf16 for training, fp16 for inference timing.** bf16 has the same number range as
  fp32 but less precision. Our uncertainty loss divides by a predicted scale `b`, which can overflow
  in fp16. With bf16 we also don't need a gradient scaler. It cost only about 7% speed versus fp16 on our GPU.
  *Alternative:* fp32 (about 1.3× slower, 2× the memory) or fp16 + GradScaler.
- **Windows specifics:** DataLoader code lives under `if __name__ == "__main__":` (Windows starts workers
  by re-importing the script). We use few workers and no `torch.compile`.

## Reproducibility
- `seed_everything(seed)` fixes Python, NumPy and PyTorch seeds. Every run saves its exact config, the git hash
  and the library versions next to its metrics (`results/runs/<name>/`).
- We keep `cudnn.benchmark=True` for speed. cuDNN then picks the fastest algorithm, which can differ from run
  to run in the last few bits. So same-seed runs are statistically the same but not bit-identical.
  That is also why every ablation uses 3 seeds and reports mean ± std.
- *Alternative:* `cudnn.deterministic=True`. It is bit-exact but slower, and we have only about 3 GPU hours.

## Configs
- One YAML file per experiment. An ablation config says `base: student_base.yaml` and changes exactly one
  field, so "one factor at a time" can be checked just by reading the file.

## Data
- **Training data = DAVIS-2017 (480p), not Vimeo-90K.** The Vimeo-90K server returned 403 Forbidden
  (checked 2026-12-01 with two different clients). The only Hugging Face copies are third-party, have no licence
  and lack the triplet structure. DAVIS was the fallback already written into our plan, and it comes from its official server.
- **Split by video sequence, never by frame.** Neighbouring frames of one clip are almost identical. If frame 10
  were in train and frame 11 in test, the test would measure memory, not generalisation.
- **Shifted test set = SNU-FILM Hard + Extreme.** Same task, but bigger motion (frame gap 8 and 16 at 1280×720 instead of
  consecutive frames at 854×480). We fetched only the 2,623 frames the official lists use (2.35 GiB of a 19.9 GiB zip),
  using HTTP range reads.
- **The lock:** `data/LOCKED_SHIFT.txt` stores a SHA-256 hash of every SNU-FILM file. Code can read it only through
  `open_locked(final=True)`, which checks the hashes and writes a timestamped line to `results/final_eval_log.txt`.
  So we can *show* the examiner how often, and when, the test set was touched.

## Teacher (Practical-RIFE v4.26)
- What it is: a pretrained flow-based VFI model (5.66M params, MIT licence). Five blocks refine two flows
  (t→0, t→1) from coarse to fine, plus a mask that says which warped frame to trust per pixel.
- Why: it is the "upper reference", and it is the source of **distillation** targets that make our short training work.
- Safety: the weights are loaded with `torch.load(weights_only=True)`, which cannot run code hidden in a pickle.
  Precompiled `.pyc` files shipped inside the zip were deleted unread. We use our own reviewed copy of the architecture.
- Sanity check (`scripts/test_teacher.py`): on a synthetic 8 px shift with known ground truth it gives 53.0 dB, versus
  27.3 dB for averaging, and finds the correct 4 px flow. It takes about 25 ms per 720p frame on our GPU.

## Data analysis finding: DAVIS already has a lot of motion (results/data_analysis.json, figures/motion_hist.png)
- Median mean-flow I0→I1 (Farnebäck, native px): DAVIS train 11.8, test_id 8.6; SNU Easy 1.4, Medium 2.9,
  Hard 5.1, Extreme 9.6 (95th-percentile flow: train 24.1 vs Extreme 29.2).
- Why: DAVIS is 24 fps and we use *consecutive* frames, so objects move a lot between them. SNU-FILM comes from 240 fps
  GoPro and YouTube footage; Hard and Extreme skip 8 and 16 frames, which is about the same as 30 fps and 15 fps.
- Consequence: against DAVIS, SNU-FILM is mainly a **source/resolution/camera** shift (1280×720, mixed aspect ratios,
  GoPro and YouTube footage). Only the most extreme motions are larger than in train. We report this honestly instead of claiming a motion shift.
- Caveat: Farnebäck under-estimates very large motion, so Extreme's true motion is probably somewhat higher.

## Baselines and teacher (results/eval/summary.json), full 854×480 frames
- val: duplicate 20.26 dB, average 22.43 dB, RIFE 27.72 dB. test_id: 20.31 / 22.54 / 27.78 dB.
- So the "student beats the best non-learned baseline by ≥ 2 dB" target means ≥ 24.5 dB on test_id.
  The teacher shows that about 27.8 dB is reachable.
- These are far below Vimeo-90K numbers (~35 dB) because DAVIS has much larger motion. They are not comparable to published Vimeo results.

## Two shift axes (replaces the earlier Farnebäck-based finding above; see RESULTS.md for the table)
- **SNU-FILM Hard/Extreme = camera/resolution shift.** With RAFT flow its motion is similar to or below train,
  in raw px (Extreme 12.0 vs train 16.9) and even more so as % of the image diagonal (0.94 vs 1.73).
- **Skip-frame set = motion shift on the same scenes.** It uses (t−3, t, t+3) from test_id sequences only:
  3.4× test_id motion, about 2× train. Because the scenes are the same as test_id, a PSNR drop can be blamed on motion alone.
- **Why RAFT, not Farnebäck:** Farnebäck saturates. Skipping 3 frames should give about 3× motion, but it reported 1.48×,
  while RAFT reported 2.81×. RAFT is a separate pretrained flow network (not our teacher, not trained by us).
  Our earlier Farnebäck numbers under-counted, though the conclusion about SNU-FILM did not change.
- **k was chosen without looking at any model's results:** only flow on input frames, with the same middle frames for every k.
- **Both sets were locked before training.** The lock file stores SHA-256 hashes; reading without `--final` raises an error,
  and every access is logged with time, purpose and git commit.

## Student model (src/models/student.py), about 2.09M params at width 1.0
- **What:** a small RIFE-style coarse-to-fine flow network. Three blocks at 1/4, 1/2 and full resolution each *correct*
  the two intermediate flows (t→0, t→1) and a blend mask. The frames are warped with the flows and blended, then a small
  refinement head adds an RGB correction and predicts **log b**, the per-pixel uncertainty.
- **Why flow-based:** to create the middle frame you must know *where things move*. Flow + warping moves real pixels
  instead of inventing them, so it is cheap and sharp. *Alternative:* kernel-based methods (AdaCoF) or plain U-Nets that
  output the frame directly. These are blurrier on large motion, or bigger.
- **Why RIFE-style rather than IFRNet-style:** our teacher is RIFE, so the student's flows and mask mean the same thing as
  the teacher's. That keeps distillation simple and makes explanation figures easy to compare.
- **Width multiplier:** 0.5 / 0.75 / 1.0 gives 0.59M / 1.22M / 2.09M params (size study in §7).
- **Padding:** inputs are padded to a multiple of 32 (replicate) and cropped back, so any resolution works.

## Losses (src/losses.py)
- **Charbonnier** = smooth L1, the standard VFI reconstruction loss. **Census** compares local brightness patterns, so it
  is robust to lighting changes and sharpens edges. **Distillation** (weight 0.5) = imitate RIFE's output on the same crop.
- **Laplace NLL** (weight 0.1): |error|/b + log b is smallest when b = the expected error, so b *learns to predict the error*.
  We **detach** the prediction inside this loss, so it trains only the uncertainty output and cannot make the image worse.

## Training schedule (results/time_budget.md, results/timing_probe.json)
- Measured 6.86 it/s (batch 12, 256² crops, bf16, distillation), 2.15 GB VRAM, GPU waits for data 0.1% of the time
  (thanks to the uint8 memmap cache).
- Ablations: **1,500 iterations** each (cut from 3,500 to fit 15 runs into about 1 h). Final model: 8,000 iterations.
- **Early stopping on val:** every 500 iterations we compute PSNR on a *fixed* set of 128 val triplets and keep the best
  checkpoint. Test sets are never used for this.
- **Windows detail:** DataLoader workers get a pickled copy of the dataset. We open the memmap lazily inside each worker,
  otherwise pickling would copy the 5.7 GB array.

## Student collapse and the fix (results/dev_runs/README.md) — important viva story
- **Symptom:** our first student (designed from scratch, 2.1M params) scored the same as frame averaging. Diagnosis: its
  flow was about 0 px (teacher: about 7 px) and its blend mask was a constant 0.5, so it had learned "average the frames".
- **Why:** finding correspondences (which pixel in frame 0 matches which in frame 1) is the hard part of VFI and needs
  long training (RIFE: ~300 epochs, 8 GPUs). Early in training, without correspondence ability, the loss-minimising
  guess for a flow whose direction is unknown is zero. A single fixed batch could be learned (memorised), varied data could not.
- **What did not help** (each tested for 300–500 steps): output distillation, flow distillation at 0.01 / 0.1 / 1.0,
  5× learning rate, turning off augmentation, looser gradient clipping, bf16 vs fp32 (ruled out).
- **Fix = prune + distil:** the student is now RIFE with 3 of its 5 flow blocks (scales 16, 4, 1), each thinned to a
  `width` fraction of its channels, chosen by importance (|beta| × L1 norm of the filter, i.e. *structured pruning*).
  Weights are copied from the teacher, then fine-tuned with distillation. Before any training, width 1.0 already scores
  25.7 dB on val, and 27.2 dB on test_id after 500 iterations.
- **Alternative:** train the from-scratch design for days on Colab/Kaggle. We report it as future work.
- **Honesty point:** the student now inherits the teacher's knowledge, so "student vs teacher" measures compression loss,
  not learning from zero. The no-distillation ablation still trains with ground truth only, from the same pruned start.

## Decision record: adopting the teacher-initialised student (asked by the team, answered honestly)
- **Decided on val, not test.** In order: (1) zero-shot check on 64 DAVIS **val** triplets gave 25.69 dB for the pruned
  width-1.0 student vs 22.89 dB for averaging; (2) teacher initialisation was wired into training; (3) only then did two
  500-iteration check runs produce numbers.
- **But test_id was seen.** Those check runs (and the earlier collapsed runs) automatically evaluated DAVIS test_id next to val,
  and 27.16 dB was quoted in a status report. No choice used it, but it was visible, so it is listed in RESULTS.md → Limitations.
- **Rule since then:** training evaluates val only (`train_vfi.py`). Test sets are evaluated once, for the chosen models.
  The locked sets (snu, skip, davis_test) cannot be read without `--final`.

## New data roles (Vimeo-90K as main training set)
- train/val = Vimeo train list (val = 5% held out by clip group); test_id = official Vimeo test list.
- Locked shifts: SNU-FILM Hard/Extreme (camera/resolution/motion), DAVIS test_id 12 clips (real-world source),
  DAVIS skip set (motion on the same 12 clips). The other 78 DAVIS clips were used in development, so they are context only.
- Why the 78 are not a clean test: we looked at them while debugging and choosing the design. A test set must be
  data that never influenced any decision.

## Efficiency framing: pruned + distilled RIFE (two Phase-3 strategies in one model)
- **Pruning:** depth (3 of 5 flow blocks) and width (channel selection by importance, structured, so really faster).
- **Distillation:** the teacher's output and flow supervise the fine-tuning.
- **Evidence it was needed:** the from-scratch runs in results/dev_runs/ collapsed to averaging.

## Where the Vimeo-90K data came from, and the one-line discrepancy
- **What:** the official server (MIT CSAIL) returned 403, so we used a Kaggle re-upload of the full official triplet set
  (URL in README). We trained only after `scripts/check_vimeo.py` checked it.
- **Why we trust it:** it has the original CSAIL readme. Both list files are present. All 55,095 listed triplets have
  im1–im3 at 448×256. There is no test ID in the train list.
- **The discrepancy:** the train list has 51,313 IDs, while the paper says 51,312. The extra entries are all
  well-formed, unique and sorted. We accepted them and documented it (RESULTS.md Limitations), because we only sample
  15,000 train triplets anyway.
- **Alternative:** the official zip via another network or Colab. We wrote a Colab notebook for this, but the mirror
  was faster.
- **Subset:** 15,000 train IDs from `random.Random(0).sample`, the same rule as the Colab notebook. They are saved in
  `results/data_checks/vimeo_train_subset_ids.txt`. Val is 5% of these, held out by 5-digit clip group, so that
  neighbouring clips never sit on both sides.

## Short-schedule check and learning-rate check (Vimeo val only, 2026-12-01)
- **Short-schedule check:** can ablations run at 300 iterations instead of 1,500? **FAIL**: Spearman ρ 0.00, different
  best config, 3 sign flips (`results/schedule_check.md`). The reason is that every student starts at the teacher's quality,
  loses 1–2 dB in the first ~100 steps at the full learning rate, then recovers. A 300-step run mostly measures how
  fast a config recovers, not where it ends. So ablations stay at 1,500 iterations, and the 1,500-iteration seed-0 runs
  are reused (renamed, with a note in each folder).
- **Approved cuts to fit the 3 h budget:** final student 5,000 iterations instead of 8,000; QC classifier with one seed per loss.
- **Learning-rate check (rule fixed before running: adopt only if > +0.10 dB on full val):** LR 5e-5 gave 33.86 dB vs
  33.80 dB at 2e-4 (+0.06 dB), so we kept 2e-4. The lower LR does remove the early dip (val-128 subset at step 500:
  34.49 vs 32.84 dB), but by step 1,500 both end at almost the same place.
- **Honest point:** after 1,500 steps the width-1.0 student is still ~0.4 dB below the frozen teacher on val
  (33.8 vs 34.24 dB), with only 3 of the teacher's 5 flow blocks and 70% of its parameters. It does not beat the teacher.

## Efficiency study: what we found, and the slim head (results/efficiency_run1.md -> results/efficiency.md)
- **First run (efficiency_run1):** the pruned students had 30–81% fewer parameters, but were NOT faster than the
  teacher (720p FP16, batch 1: 14–15 ms vs 15.7 ms).
- **Why (measured with a per-module FLOP count):** removing two flow blocks saved 1.75 GFLOPs, but our refinement +
  uncertainty head cost 1.98 GFLOPs (it runs at half resolution and was never pruned). So the w1.0 student had
  *more* FLOPs than the teacher (5.3 vs 5.1). On top of that, at batch 1 a small network is limited by per-layer
  GPU overhead rather than arithmetic.
- **Fix (team decision after seeing this):** a slim head at 1/4 resolution with 16 channels. GFLOPs:
  3.65 / 2.62 / 1.84 at width 1.0 / 0.75 / 0.5. It is reported as a separate efficiency variant added AFTER the
  ablations, not as a silent swap. The first run is kept as evidence.
- **Other measurements:** batched throughput (720p batch 8, 448×256 batch 32), because offline video processing
  can batch frames and then FLOPs matter more.
- **Magnitude pruning (torch.nn.utils.prune):** 30% of conv weights cost 0.03 dB after a 3-min fine-tune; 50% cost
  0.46 dB. Zeros inside dense tensors do not speed up dense GPU kernels; they only help storage or sparse hardware.
- **Pruned-only vs pruned + distilled** shows the value of distillation: +3.8 / +7.0 / +6.6 dB recovered.

## Decision policy (keep / auto-repair / flag) — chosen on val
- **What:** per generated frame, u = mean predicted Laplace b (≈ the model's own estimate of its MAE).
  u ≤ τ_flag (80th percentile on val) → insert; up to τ_reject (99th percentile) → insert + flag;
  above → do not insert (duplicate/blend fallback) + flag.
- **Why two thresholds:** among the 20% most uncertain val frames, the model's frame still beats a blend 99.4% of
  the time. Replacing them all would lower quality (34.05 → 32.64 dB). So "uncertain" means "show a human",
  and only OOD-level uncertainty (scene cuts 8×, noise 10× the normal level) means "don't insert".
- **Blind spot:** blur and low light LOWER the uncertainty while quality drops, because u measures how consistent
  the two inputs are, not how degraded they are. The QC classifier covers degraded inputs; the two parts complement
  each other.
- **Alternative:** a 3-seed deep ensemble. Same ranking quality (ρ 0.90 vs 0.91), 3× the cost, so the head wins.

## QC classifier training crash (and why QC is trained in FP32)
- **What happened:** with bf16 autocast, 3 of 7 QC training runs died at a random step (300–900) with a native
  "Fatal Python error: Aborted" inside `loss.backward()` / `opt.step()`. A crashed run writes no result. One retry
  loop also hung, probably on a Windows abort dialog.
- **Diagnosis:** Python's fault handler showed the main thread inside the backward/optimizer step, so the abort comes
  from native GPU code, not from our data code. The VFI networks (no depthwise convolutions) never crashed in bf16.
  MobileNetV3 is built from depthwise convolutions, so the most likely cause is the bf16 depthwise-conv backward on
  this new GPU architecture (sm_120). This is not proven.
- **Fix:** QC training and inference run in FP32 (the model has 1.5M params, so it costs little); pinned memory is off.
  All 6 QC runs were re-trained this way so CE and focal are compared under identical settings. The bf16 runs
  are archived in `results/archive_qc_bf16/`.
- **QC rejection threshold:** first rule = "lowest confidence whose accepted frames reach 99% accuracy on val". The
  classifier is already 99.1% accurate on val, so that rule flagged nothing, and the pipeline smoke test showed 2 false
  "glitch" repairs at confidence ~0.89. Tightened to 99.5% on val only, before any test-set evaluation.

## Final results in one minute (single --final evaluation, commit aaf35ff)
- **Verdict GO.** The student beats frame averaging by +7.79 dB on Vimeo test_id (target +2) and is only 0.07 dB below
  the RIFE teacher, with 70% of its parameters. It runs at 15.8 ms per 720p frame (target 100 ms) with 3.95M
  params (target 25M).
- **Shift.** SNU-FILM costs 6.2 dB (the teacher loses 5.8), and we stay 4–4.6 dB above averaging on SNU-FILM and DAVIS.
  On the 3×-motion skip set every method fails (about 20 dB), and the policy refuses 57% of frames there.
- **Uncertainty works.** ρ = 0.92 on test_id, still 0.45–0.77 under shift, and rejecting the most uncertain 20% gains
  +0.7 to +1.6 dB. The system inserts fewer unflagged frames the less familiar the data (76% → 51% → 43% → 15%).
- **The one missed target:** QC macro-F1 on unseen corruption types is 73.4% (target 75%). Real H.264/H.265 artefacts
  were never in training (JPEG only). High-cost recall stays at 99%, so auto-repair triggers are still caught.
- **Where compression hurts:** very large motion. On a motorbike tracking shot the teacher is 4–8 dB better, because we
  pruned its 1/8- and 1/2-scale flow blocks.
- **If asked "what next":** keep a 1/8-scale block; train on large-motion data; real codecs in QC training; decide on a
  high percentile of b plus a motion-magnitude rule; add an LPIPS loss.
