# Environment report

- OS: Windows-10-10.0.26300-SP0
- Python: 3.11.9 (C:\CODES\Projects\DNN-Project\vfi_project\.venv\Scripts\python.exe)
- torch: 2.11.0+cu128, torchvision: 0.26.0+cu128
- torch built with CUDA: 12.8, cuDNN: 91900
- torch.cuda.is_available(): True
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- VRAM: 7.93 GiB, SMs: 26
- Compute capability: sm_120
- Arch list in this torch build: sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
- sm_120 supported by build: True
- bf16 supported: True

## Real CUDA op test (Conv2d fwd+bwd, batch 8, 6x256x256)

| precision | ms/iter | peak VRAM (MB) | loss finite | grad finite |
|---|---|---|---|---|
| fp32 | 13.4 | 560 | True | True |
| bf16 | 11.0 | 303 | True | True |
| fp16 | 10.3 | 302 | True | True |

- Disk free on project drive: 333.6 GiB

## Notes

- Driver: NVIDIA 617.71 (driver CUDA 13.4, so it runs the cu128 wheels). VRAM per nvidia-smi: 8151 MiB.
- Earlier on 2026-12-01 Windows had disabled the GPU (Device Manager code 43).
  It was fixed outside this session. If CUDA ever shows 0 devices again, check Device Manager first.
- Timings come after 5 warm-up iterations (cuDNN autotune excluded). The first run without warm-up
  showed about 1.9 s/iter fp32, which was all one-time startup cost.
- Mixed-precision choice for training: **bf16 autocast**. It is only about 7% slower than fp16 here,
  but it has the same exponent range as fp32. So it needs no GradScaler and does not overflow
  in the Laplace-NLL `log b` / `1/b` terms. fp16 is used for inference latency numbers.
- The charger was connected during the test. The GPU idles at P4/315 MHz and boosts to 3090 MHz under load.
  Set the Windows power mode to "Best performance" before long runs.
- Windows: DataLoader code goes under `if __name__ == "__main__":`, starting with num_workers=2.
  No torch.compile. pathlib everywhere.
