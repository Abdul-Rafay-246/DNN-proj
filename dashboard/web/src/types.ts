export type Split = {
  key: string
  label: string
  role: "train" | "val" | "test" | "shift" | "context"
  triplets: number
  resolutions: string[]
  motion_median_px: number
  motion_p90_px: number
  brightness_mean: number
}

export type MethodScore = { label: string; psnr: number; ssim: number; lpips?: number; n: number }

export type Stats = {
  splits: Split[]
  training: {
    run: string
    train_triplets_used: number
    train_pool_ids: number | null
    crop: number
    iters: number
    batch: number
    lr: number
    loss: Record<string, string | number>
    params_M: number
    train_minutes: number
    peak_vram_gb: number
    val_psnr: number
    val_ssim: number
    val_lpips: number
    curve: { loss: [number, number][]; recon_l1: [number, number][]; val_psnr: [number, number][] }
  }
  test: { key: string; label: string; methods: Record<string, MethodScore> }[]
  qc: Record<string, { acc: number; macro_f1: number; recall_per_class: Record<string, number> }>
  uncertainty: Record<string, { n: number; spearman_u_vs_mae: number }>
  thresholds: { tau_flag: number; tau_reject: number } | null
}

export type LogRow = {
  out_frame: number
  type: "original" | "generated"
  src: string
  qc?: string | null
  qc_conf?: number | null
  u?: number | null
  action: string
}

export type Job = {
  id: string
  name: string
  model: "full" | "slim"
  status: "queued" | "reading" | "loading" | "processing" | "writing" | "done" | "error"
  message: string
  progress: number
  n_in?: number
  n_out?: number
  fps_in?: number
  fps_out?: number
  size?: [number, number]
  seconds?: number
  summary?: { repaired: number; flagged: number; not_inserted: number; inserted: number }
  log?: LogRow[]
}
