# Development runs (not part of the reported ablations)

Kept as evidence for the "student collapse" diagnosis (NOTES_FOR_VIVA.md). All runs were on DAVIS, and decisions were made on **val** only.

| Run | What | Result |
|---|---|---|
| base_s0, abl_loss_l1_s0 | student from scratch, 1,500 it, output distillation only | val ≈ test_id ≈ frame averaging (22.3–22.7 dB). Mean flow 0.25 px vs teacher 7.15 px, mask 0.51 ± 0.02 = collapse to averaging |
| verify_flowdistill (not kept) | from scratch + flow distillation 0.01 → 0.1 | still 0.20 px flow, val ≈ 22 dB |
| debug loop (scratchpad) | real data loop: augmentation on/off, lr 1e-3, flow weight 1.0 | flow stays < 0.6 px in every case. A FIXED batch is learned (memorisation), varied batches are not |
| verify_w1.0 | pruned-teacher init, width 1.0, 500 it | val 27.37 / test_id 27.16 dB, flow 5.7 px |
| verify_w0.5 | pruned-teacher init, width 0.5, 500 it | val 24.90 / test_id 24.93 dB, flow 4.7 px |
