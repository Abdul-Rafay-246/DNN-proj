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
