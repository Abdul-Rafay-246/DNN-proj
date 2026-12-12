import * as React from "react"
import { Reveal, Typewriter, fmt, useTip, useWidth } from "@/lib/ink"
import type { Split, Stats } from "@/types"

const INK2 = "#3b3630"
const INK3 = "#6b6358"
const RULE = "rgba(11,10,9,0.14)"
const ROLE: Record<Split["role"], { label: string; fill: string }> = {
  train: { label: "Training", fill: INK2 },
  val: { label: "Validation", fill: "#a07b41" },
  test: { label: "Test (in-distribution)", fill: "#711a11" },
  shift: { label: "Test (shifted, locked)", fill: "#5f7a8a" },
  context: { label: "Dev context only", fill: "url(#hatch)" },
}
const METHOD: Record<string, { fill: string; label: string }> = {
  duplicate: { fill: "#5f7a8a", label: "Duplicate frame" },
  average: { fill: "#a07b41", label: "Blend average" },
  teacher: { fill: "transparent", label: "RIFE teacher (ring)" },
  student_final_s0: { fill: "#711a11", label: "Our student" },
}

function Hatch() {
  return (
    <defs>
      <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="6" height="6" fill="#efe8da" />
        <line x1="0" y1="0" x2="0" y2="6" stroke={INK2} strokeWidth="2.2" />
      </pattern>
    </defs>
  )
}

function Swatch({ fill }: { fill: string }) {
  const bg = fill === "url(#hatch)" ? `repeating-linear-gradient(135deg, ${INK2} 0 2px, #efe8da 2px 5px)` : fill
  return <i className="sw" style={{ background: bg }} />
}

function Legend({ items }: { items: { label: string; fill: string }[] }) {
  return (
    <div className="legend" style={{ marginBottom: 12 }}>
      {items.map((i) => <span key={i.label}><Swatch fill={i.fill} />{i.label}</span>)}
    </div>
  )
}

/* ---------------------------------------------------------------- triplets per split (horizontal bars) */
function SplitBars({ splits }: { splits: Split[] }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const tip = useTip()
  const labelW = W < 480 ? 118 : 160
  const row = 26, gap = 6, padR = 58
  const H = splits.length * (row + gap)
  const max = Math.max(...splits.map((s) => s.triplets))
  const x = (v: number) => (v / max) * (W - labelW - padR)
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Number of frame triplets in each data split">
        <Hatch />
        {splits.map((s, i) => {
          const y = i * (row + gap)
          const w = Math.max(3, x(s.triplets))
          return (
            <g key={s.key} {...tip(s.label, [ROLE[s.role].label, `${fmt(s.triplets)} triplets`, `resolution ${s.resolutions.length > 2 ? "mixed (" + s.resolutions.length + " sizes)" : s.resolutions.join(", ")}`])} tabIndex={0}>
              <rect x={0} y={y - 2} width={W} height={row + 4} fill="transparent" />
              <text x={labelW - 10} y={y + row / 2 + 4} textAnchor="end" fontSize={W < 480 ? 11 : 12.5} fill="#0b0a09">{W < 480 ? s.label.replace("Vimeo-90K ", "Vimeo ").replace("validation", "val") : s.label}</text>
              <path
                d={`M${labelW},${y + 2} h${w - 4} a4,4 0 0 1 4,4 v${row - 8} a4,4 0 0 1 -4,4 h${-(w - 4)} z`}
                fill={ROLE[s.role].fill}
                stroke={s.role === "context" ? INK2 : "none"}
                strokeWidth={1.2}
              />
              <text x={labelW + w + 8} y={y + row / 2 + 4} fontSize={12} fill="#0b0a09">{fmt(s.triplets)}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/* ---------------------------------------------------------------- motion per split (dot + whisker, log scale) */
function MotionPlot({ splits }: { splits: Split[] }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const tip = useTip()
  const labelW = W < 480 ? 118 : 160
  const row = 24, top = 4, axisH = 26
  const H = top + splits.length * row + axisH
  const lo = Math.log10(1), hi = Math.log10(200)
  const x = (v: number) => labelW + ((Math.log10(Math.max(1, v)) - lo) / (hi - lo)) * (W - labelW - 16)
  const ticks = [1, 3, 10, 30, 100]
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Median and 90th percentile motion in pixels for each split, log scale">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={H - axisH + 4} stroke={RULE} />
            <text x={x(t)} y={H - 6} textAnchor="middle" fontSize={11} fill={INK3}>{t}px</text>
          </g>
        ))}
        {splits.map((s, i) => {
          const y = top + i * row + row / 2
          const fill = ROLE[s.role].fill === "url(#hatch)" ? INK2 : ROLE[s.role].fill
          return (
            <g key={s.key} tabIndex={0} {...tip(s.label, [`median motion ${s.motion_median_px} px`, `90th percentile ${s.motion_p90_px} px`, `mean brightness ${s.brightness_mean}`])}>
              <rect x={0} y={y - row / 2} width={W} height={row} fill="transparent" />
              <text x={labelW - 10} y={y + 4} textAnchor="end" fontSize={W < 480 ? 11 : 12.5} fill="#0b0a09">{W < 480 ? s.label.replace("Vimeo-90K ", "Vimeo ").replace("validation", "val") : s.label}</text>
              <line x1={x(s.motion_median_px)} x2={x(s.motion_p90_px)} y1={y} y2={y} stroke={fill} strokeWidth={2} strokeLinecap="round" />
              <line x1={x(s.motion_p90_px)} x2={x(s.motion_p90_px)} y1={y - 5} y2={y + 5} stroke={fill} strokeWidth={2} strokeLinecap="round" />
              <circle cx={x(s.motion_median_px)} cy={y} r={5} fill={fill} stroke="#f6ecd6" strokeWidth={2} />
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/* ---------------------------------------------------------------- line chart with a crosshair */
function LineChart({ points, label, unit, color, height = 200, digits = 3, xLabel = "iteration" }: {
  points: [number, number][]; label: string; unit: string; color: string; height?: number; digits?: number; xLabel?: string
}) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const [hover, setHover] = React.useState<number | null>(null)
  const tip = useTip()
  const padL = 46, padR = 12, padT = 10, padB = 28
  if (!points.length) return <p className="small muted">No log found.</p>
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1])
  const x0 = Math.min(...xs), x1 = Math.max(...xs)
  let y0 = Math.min(...ys), y1 = Math.max(...ys)
  const pad = (y1 - y0) * 0.08 || 0.5
  y0 -= pad; y1 += pad
  const X = (v: number) => padL + ((v - x0) / (x1 - x0 || 1)) * (W - padL - padR)
  const Y = (v: number) => padT + (1 - (v - y0) / (y1 - y0)) * (height - padT - padB)
  const d = points.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("")
  const yt = [0, 0.5, 1].map((k) => y0 + pad + k * (y1 - y0 - 2 * pad))
  const xt = [x0, (x0 + x1) / 2, x1]
  const h = hover !== null ? points[hover] : null
  const move = (e: React.MouseEvent<SVGRectElement>) => {
    const r = (e.currentTarget as SVGRectElement).getBoundingClientRect()
    const v = x0 + ((e.clientX - r.left) / r.width) * (x1 - x0)
    let best = 0
    points.forEach((p, i) => { if (Math.abs(p[0] - v) < Math.abs(points[best][0] - v)) best = i })
    setHover(best)
    tip(label, [`${xLabel} ${fmt(points[best][0])}`, `${points[best][1].toFixed(digits)} ${unit}`]).onMouseMove(e)
  }
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={height} role="img" aria-label={`${label} over ${xLabel}`}>
        {yt.map((t, i) => (
          <g key={i}>
            <line x1={padL} x2={W - padR} y1={Y(t)} y2={Y(t)} stroke={RULE} />
            <text x={padL - 8} y={Y(t) + 4} textAnchor="end" fontSize={11} fill={INK3}>{t.toFixed(digits > 2 ? 2 : 1)}</text>
          </g>
        ))}
        {xt.map((t, i) => (
          <text key={i} x={X(t)} y={height - 8} textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"} fontSize={11} fill={INK3}>{fmt(t)}</text>
        ))}
        <path d={d} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        {points.length <= 12 ? points.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={4} fill={color} stroke="#f6ecd6" strokeWidth={2} />) : null}
        {h ? (
          <g pointerEvents="none">
            <line x1={X(h[0])} x2={X(h[0])} y1={padT} y2={height - padB} stroke="#0b0a09" strokeDasharray="3 3" />
            <circle cx={X(h[0])} cy={Y(h[1])} r={5} fill={color} stroke="#f6ecd6" strokeWidth={2} />
          </g>
        ) : null}
        <rect x={padL} y={padT} width={W - padL - padR} height={height - padT - padB} fill="transparent"
          onMouseMove={move} onMouseLeave={(e) => { setHover(null); tip("", []).onMouseLeave() ; void e }} />
      </svg>
    </div>
  )
}

/* ---------------------------------------------------------------- test PSNR (dot plot per test set) */
function TestDots({ test }: { test: Stats["test"] }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const tip = useTip()
  const labelW = W < 480 ? 96 : 130
  const row = 44, top = 6, axisH = 26
  const H = top + test.length * row + axisH
  const all = test.flatMap((t) => Object.values(t.methods).map((m) => m.psnr))
  const lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 1)
  const x = (v: number) => labelW + ((v - lo) / (hi - lo)) * (W - labelW - 20)
  const ticks: number[] = []
  for (let t = Math.ceil(lo / 2) * 2; t <= hi; t += 2) ticks.push(t)
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Mean PSNR in decibels for each method on each test set">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={H - axisH + 4} stroke={RULE} />
            <text x={x(t)} y={H - 6} textAnchor="middle" fontSize={11} fill={INK3}>{t} dB</text>
          </g>
        ))}
        {test.map((t, i) => {
          const y = top + i * row + row / 2
          const ms = Object.entries(t.methods)
          const vals = ms.map(([, m]) => m.psnr)
          const st = t.methods.student_final_s0
          return (
            <g key={t.key}>
              <text x={labelW - 12} y={y + 4} textAnchor="end" fontSize={W < 480 ? 11 : 12.5} fill="#0b0a09">{t.label}</text>
              <line x1={x(Math.min(...vals))} x2={x(Math.max(...vals))} y1={y} y2={y} stroke={RULE} strokeWidth={2} />
              {ms.map(([k, m]) => (
                <g key={k} tabIndex={0} {...tip(`${t.label} · ${METHOD[k]?.label ?? m.label}`, [`PSNR ${m.psnr.toFixed(2)} dB`, `SSIM ${m.ssim.toFixed(4)}`, m.lpips != null ? `LPIPS ${m.lpips.toFixed(4)}` : "", `${fmt(m.n)} triplets`].filter(Boolean))}>
                  <circle cx={x(m.psnr)} cy={y} r={11} fill="transparent" />
                  {k === "student_final_s0"
                    ? <circle cx={x(m.psnr)} cy={y} r={7} fill={METHOD[k].fill} stroke="#f6ecd6" strokeWidth={2} />
                    : <circle cx={x(m.psnr)} cy={y} r={k === "teacher" ? 9 : 5.5} fill={k === "teacher" ? "none" : METHOD[k]?.fill ?? INK2} stroke={k === "teacher" ? INK2 : "#f6ecd6"} strokeWidth={2} />}
                </g>
              ))}
              {st ? <text x={x(st.psnr)} y={y - 12} textAnchor="middle" fontSize={11} fill="#0b0a09">{st.psnr.toFixed(2)}</text> : null}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/* ---------------------------------------------------------------- QC recall per class (two-series bars) */
function RecallBars({ series }: { series: { label: string; fill: string; values: Record<string, number> }[] }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const tip = useTip()
  const classes = Object.keys(series[0]?.values || {})
  const H = 200, padB = 26, padT = 18, padL = 34
  const groupW = (W - padL) / Math.max(1, classes.length)
  const barW = Math.min(30, (groupW - 18) / series.length - 2)
  const Y = (v: number) => padT + (1 - v) * (H - padT - padB)
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Quality-check recall per defect class">
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={padL} x2={W} y1={Y(t)} y2={Y(t)} stroke={RULE} />
            <text x={padL - 6} y={Y(t) + 4} textAnchor="end" fontSize={11} fill={INK3}>{t * 100}%</text>
          </g>
        ))}
        {classes.map((c, ci) => {
          const gx = padL + ci * groupW + (groupW - series.length * (barW + 2)) / 2
          return (
            <g key={c}>
              {series.map((s, si) => {
                const v = s.values[c] ?? 0
                const bx = gx + si * (barW + 2), by = Y(v), bh = Math.max(2, Y(0) - by)
                return (
                  <g key={s.label} tabIndex={0} {...tip(`${c} · ${s.label}`, [`recall ${(v * 100).toFixed(1)}%`])}>
                    <path d={`M${bx},${Y(0)} v${-(bh - 4)} a4,4 0 0 1 4,-4 h${barW - 8} a4,4 0 0 1 4,4 v${bh - 4} z`} fill={s.fill} />
                  </g>
                )
              })}
              <text x={padL + ci * groupW + groupW / 2} y={H - 8} textAnchor="middle" fontSize={11.5} fill="#0b0a09">{c}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/* ---------------------------------------------------------------- the chapter */
export function DataStats({ stats }: { stats: Stats | null }) {
  const [showTable, setShowTable] = React.useState(false)
  if (!stats) return <p className="small muted">The stats could not be loaded. Is the server running?</p>
  const sp = stats.splits
  const by = (r: Split["role"]) => sp.filter((s) => s.role === r)
  const sum = (a: Split[]) => a.reduce((n, s) => n + s.triplets, 0)
  const tr = stats.training
  const roles = (Object.keys(ROLE) as Split["role"][]).filter((r) => by(r).length)
  const qcSeries = [
    stats.qc.test_id && { label: "Vimeo test", fill: INK2, values: stats.qc.test_id.recall_per_class },
    stats.qc.shift_snu && { label: "SNU-FILM (shifted)", fill: "#711a11", values: stats.qc.shift_snu.recall_per_class },
  ].filter(Boolean) as { label: string; fill: string; values: Record<string, number> }[]

  const tiles = [
    { k: "TRAINING", v: sum(by("train")), s: `Vimeo-90K triplets · ${by("train")[0]?.resolutions[0] ?? ""}`, fill: ROLE.train.fill },
    { k: "VALIDATION", v: sum(by("val")), s: "held out by clip group", fill: ROLE.val.fill },
    { k: "TEST", v: sum(by("test")), s: "official Vimeo test list", fill: ROLE.test.fill },
    { k: "SHIFTED TEST", v: sum(by("shift")), s: `${by("shift").length} locked sets · DAVIS, skip, SNU`, fill: ROLE.shift.fill },
  ]

  return (
    <>
      <div className="tiles" style={{ marginBottom: 24 }}>
        {tiles.map((t, i) => (
          <Reveal key={t.k} delay={i * 0.07} tilt={i % 2 ? 1 : -1}>
            <div className="panel tile">
              <span className="tile-k"><Swatch fill={t.fill} />{t.k}</span>
              <span className="tile-v">{fmt(t.v)}</span>
              <span className="tile-s">{t.s}</span>
            </div>
          </Reveal>
        ))}
      </div>

      <div className="data-grid">
        <Reveal className="span-7" tilt={-1}>
          <div className="panel card">
            <div className="card-head"><h3 className="card-title">Triplets in every split</h3></div>
            <p className="card-note">A triplet is three frames: the model sees the outer two and learns to draw the middle one.</p>
            <Legend items={roles.map((r) => ROLE[r])} />
            <SplitBars splits={sp} />
          </div>
        </Reveal>

        <Reveal className="span-5" tilt={1} delay={0.1}>
          <div className="panel card">
            <div className="card-head"><h3 className="card-title">How far things move</h3></div>
            <p className="card-note">Dot = median motion between frames, whisker = 90th percentile. Log scale. The shifted sets move far more than the training data.</p>
            <MotionPlot splits={sp} />
          </div>
        </Reveal>
      </div>

      <div style={{ margin: "56px 0 24px" }}>
        <Typewriter text={`Chapter V, page two. Training: ${fmt(tr.iters)} steps on ${fmt(tr.train_triplets_used)} triplets, ${tr.train_minutes} minutes on one laptop GPU.`} />
      </div>

      <div className="data-grid">
        <Reveal className="span-8" tilt={-1}>
          <div className="panel card">
            <div className="card-head">
              <h3 className="card-title">Training loss</h3>
              <span className="small muted">every 50 steps</span>
            </div>
            <p className="card-note">Total loss: L1 reconstruction + distillation from the RIFE teacher + Laplace uncertainty NLL. It goes negative because of the NLL term.</p>
            <LineChart points={tr.curve.loss} label="Training loss" unit="" color={INK2} height={220} />
            <h4 className="card-title" style={{ fontSize: 20, margin: "18px 0 6px" }}>Reconstruction error (L1)</h4>
            <LineChart points={tr.curve.recon_l1} label="L1 reconstruction" unit="" color="#a07b41" height={160} digits={4} />
          </div>
        </Reveal>

        <Reveal className="span-4" tilt={1} delay={0.1}>
          <div className="panel card" style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 18 }}>
            <div>
              <div className="card-head"><h3 className="card-title">Validation PSNR</h3></div>
              <p className="card-note">128px val crops, every 1,000 steps. Higher is better.</p>
              <LineChart points={tr.curve.val_psnr} label="Validation PSNR" unit="dB" color="#711a11" height={170} digits={2} />
            </div>
            <dl className="recipe">
              <dt>parameters</dt><dd>{tr.params_M}M</dd>
              <dt>steps × batch</dt><dd>{fmt(tr.iters)} × {tr.batch}</dd>
              <dt>crop</dt><dd>{tr.crop}px</dd>
              <dt>learning rate</dt><dd>{tr.lr}</dd>
              <dt>peak VRAM</dt><dd>{tr.peak_vram_gb} GB</dd>
              <dt>val PSNR / SSIM</dt><dd>{tr.val_psnr} dB / {tr.val_ssim}</dd>
              <dt>val LPIPS</dt><dd>{tr.val_lpips}</dd>
            </dl>
          </div>
        </Reveal>
      </div>

      <div style={{ margin: "56px 0 24px" }}>
        <Typewriter text="Chapter V, page three. Testing: the shifted sets were locked and opened once, after training." />
      </div>

      <div className="data-grid">
        <Reveal className="span-12" tilt={-0.6}>
          <div className="panel card">
            <div className="card-head">
              <h3 className="card-title">Frame quality on the test sets (PSNR)</h3>
              <button className="ghost-btn" type="button" onClick={() => setShowTable((v) => !v)} aria-expanded={showTable}>
                {showTable ? "Hide table" : "Show as table"}
              </button>
            </div>
            <p className="card-note">Mean PSNR of the generated middle frame against the real one. Our distilled student (red, labelled) sits right beside its much larger teacher and far above the naive baselines.</p>
            <Legend items={Object.values(METHOD)} />
            <TestDots test={stats.test} />
            {showTable ? (
              <div className="table-wrap toggle-table">
                <table>
                  <thead><tr><th>TEST SET</th><th>METHOD</th><th className="num">PSNR (dB)</th><th className="num">SSIM</th><th className="num">LPIPS</th><th className="num">TRIPLETS</th></tr></thead>
                  <tbody>
                    {stats.test.flatMap((t) => Object.entries(t.methods).map(([k, m]) => (
                      <tr key={t.key + k}>
                        <td>{t.label}</td><td><Swatch fill={METHOD[k]?.fill ?? INK2} /> {METHOD[k]?.label ?? m.label}</td>
                        <td className="num">{m.psnr.toFixed(2)}</td><td className="num">{m.ssim.toFixed(4)}</td>
                        <td className="num">{m.lpips != null ? m.lpips.toFixed(4) : "–"}</td><td className="num">{fmt(m.n)}</td>
                      </tr>
                    )))}
                  </tbody>
                </table>
              </div>
            ) : null}
          </div>
        </Reveal>

        <Reveal className="span-7" tilt={-1}>
          <div className="panel card">
            <div className="card-head"><h3 className="card-title">Bad-frame detector: recall per class</h3></div>
            <p className="card-note">
              Accuracy {stats.qc.val ? `${(stats.qc.val.acc * 100).toFixed(1)}% on validation, ` : ""}
              {stats.qc.test_id ? `${(stats.qc.test_id.acc * 100).toFixed(1)}% on Vimeo test` : ""}
              {stats.qc.shift_snu ? `, and ${(stats.qc.shift_snu.acc * 100).toFixed(1)}% on shifted SNU-FILM, where it struggles most.` : "."}
            </p>
            <Legend items={qcSeries} />
            <RecallBars series={qcSeries} />
          </div>
        </Reveal>

        <Reveal className="span-5" tilt={1} delay={0.1}>
          <div className="panel card">
            <div className="card-head"><h3 className="card-title">Does it know when it's wrong?</h3></div>
            <p className="card-note">Spearman correlation between the model's own uncertainty and its real error, per test set. Closer to 1 is better.</p>
            <UncertaintyBars u={stats.uncertainty} />
            {stats.thresholds ? (
              <p className="hint" style={{ marginTop: 12 }}>
                In the studio, a frame is flagged above u = {stats.thresholds.tau_flag.toFixed(4)} and not inserted above u = {stats.thresholds.tau_reject.toFixed(4)} (chosen on validation).
              </p>
            ) : null}
          </div>
        </Reveal>
      </div>
    </>
  )
}

function UncertaintyBars({ u }: { u: Stats["uncertainty"] }) {
  const tip = useTip()
  const names: Record<string, string> = { vimeo_test: "Vimeo test", davis_test: "DAVIS held-out", snu: "SNU-FILM", skip: "Skip-frame" }
  return (
    <div style={{ display: "grid", gap: 12 }}>
      {Object.entries(u).map(([k, v]) => (
        <div key={k} tabIndex={0} {...tip(names[k] ?? k, [`ρ = ${v.spearman_u_vs_mae.toFixed(3)}`, `${fmt(v.n)} frames`])}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 5 }}>
            <span>{names[k] ?? k}</span><span>{v.spearman_u_vs_mae.toFixed(2)}</span>
          </div>
          <div style={{ height: 12, background: "#e6dcc8", borderRadius: 2 }}>
            <div style={{ width: `${Math.max(0, v.spearman_u_vs_mae) * 100}%`, height: "100%", background: "#711a11", borderRadius: "0 4px 4px 0" }} />
          </div>
        </div>
      ))}
    </div>
  )
}
