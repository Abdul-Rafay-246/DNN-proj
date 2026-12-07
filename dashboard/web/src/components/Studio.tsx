import * as React from "react"
import { LiveOrb } from "./LiveOrb"
import { Reveal, Typewriter, fmt, useTip } from "@/lib/ink"
import type { Job, LogRow } from "@/types"

type Kind = "kept" | "generated" | "repaired" | "flagged" | "dropped"
const KIND: Record<Kind, { label: string; bg: string; note: string }> = {
  kept: { label: "Original, kept", bg: "#3b3630", note: "Input frame passed the quality check." },
  generated: { label: "Generated, inserted", bg: "#a07b41", note: "New in-between frame the model was sure about." },
  repaired: { label: "Auto-repaired", bg: "#5f7a8a", note: "Frozen or glitched input replaced by interpolation." },
  flagged: { label: "Flagged for review", bg: "#711a11", note: "Kept or inserted, but marked as uncertain." },
  dropped: { label: "Not inserted", bg: "repeating-linear-gradient(135deg, #711a11 0 3px, #efe8da 3px 6px)", note: "Too uncertain: previous frame repeated instead." },
}

function kindOf(r: LogRow): Kind {
  const a = r.action || ""
  if (a.includes("NOT inserted")) return "dropped"
  if (a.includes("repaired")) return "repaired"
  if (a.includes("FLAGGED")) return "flagged"
  return r.type === "generated" ? "generated" : "kept"
}

const STAGES: Record<Job["status"], string> = {
  queued: "Waiting for the model.",
  reading: "Reading the frames, one by one.",
  loading: "Waking the model up.",
  processing: "Checking every frame and drawing the ones in between.",
  writing: "Inking the improved video.",
  done: "Done.",
  error: "Something went wrong.",
}

const fmtBytes = (b: number) => (b > 1e6 ? (b / 1e6).toFixed(1) + " MB" : (b / 1e3).toFixed(0) + " KB")

export function Studio() {
  const [file, setFile] = React.useState<File | null>(null)
  const [preview, setPreview] = React.useState<string | null>(null)
  const [over, setOver] = React.useState(false)
  const [model, setModel] = React.useState<"full" | "slim">("full")
  const [side, setSide] = React.useState(640)
  const [secs, setSecs] = React.useState(10)
  const [job, setJob] = React.useState<Job | null>(null)
  const [err, setErr] = React.useState<string | null>(null)
  const inRef = React.useRef<HTMLVideoElement>(null)
  const outRef = React.useRef<HTMLVideoElement>(null)
  const resultRef = React.useRef<HTMLDivElement>(null)

  React.useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const pick = (f: File | undefined | null) => {
    if (!f) return
    if (!f.type.startsWith("video/") && !/\.(mp4|mov|mkv|avi|webm|m4v|gif)$/i.test(f.name)) {
      setErr("That doesn't look like a video file.")
      return
    }
    if (f.size > 500 * 1024 * 1024) {
      setErr("That file is over 500 MB. Trim it to a shorter clip first.")
      return
    }
    setErr(null)
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setJob(null)
  }

  const busy = !!job && job.status !== "done" && job.status !== "error"

  const start = async () => {
    if (!file || busy) return
    setErr(null)
    const fd = new FormData()
    fd.append("file", file)
    fd.append("model", model)
    fd.append("max_side", String(side))
    fd.append("max_seconds", String(secs))
    try {
      const r = await fetch("/api/jobs", { method: "POST", body: fd })
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail || `Upload failed (${r.status})`)
      const { id } = await r.json()
      setJob({ id, name: file.name, model, status: "queued", message: "", progress: 0 })
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    }
  }

  React.useEffect(() => {
    if (!job || !busy) return
    let alive = true
    const t = window.setInterval(async () => {
      try {
        const r = await fetch(`/api/jobs/${job.id}`)
        if (!r.ok) throw new Error(`Lost track of the job (${r.status})`)
        const j: Job = await r.json()
        if (!alive) return
        setJob(j)
        if (j.status === "error") setErr(j.message)
        if (j.status === "done") window.setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 150)
      } catch (e) {
        if (alive) setErr(e instanceof Error ? e.message : String(e))
      }
    }, 600)
    return () => { alive = false; window.clearInterval(t) }
  }, [job?.id, busy])

  return (
    <>
      <div className="studio">
        <Reveal tilt={-1.4}>
          <label
            className={"panel drop" + (over ? " is-over" : "")}
            onDragOver={(e) => { e.preventDefault(); setOver(true) }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]) }}
          >
            <input type="file" accept="video/*" aria-label="Choose a video" onChange={(e) => pick(e.target.files?.[0])} disabled={busy} />
            {preview ? (
              <div style={{ width: "100%" }}>
                <video src={preview} muted loop autoPlay playsInline />
                <div className="drop-file">
                  <span>{file?.name}</span>
                  <span className="muted">{file ? fmtBytes(file.size) : ""} · click or drop to swap</span>
                </div>
              </div>
            ) : (
              <div className="drop-empty">
                <div className="drop-mark" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 16V4" /><path d="m6 10 6-6 6 6" /><path d="M4 20h16" />
                  </svg>
                </div>
                <p className="drop-big">Drop an anime clip on the page.</p>
                <p className="small muted" style={{ margin: 0 }}>or click to choose · MP4, MOV, MKV, WebM, AVI</p>
              </div>
            )}
          </label>
        </Reveal>

        <Reveal tilt={1.4} delay={0.12}>
          <div className="panel controls">
            <div>
              <span className="field-label">MODEL</span>
              <div className="seg" role="group" aria-label="Model">
                <button type="button" aria-pressed={model === "full"} onClick={() => setModel("full")}>Full student</button>
                <button type="button" aria-pressed={model === "slim"} onClick={() => setModel("slim")}>Slim w0.75</button>
              </div>
              <p className="hint">{model === "full" ? "3.95M params · 34.05 dB on Vimeo val · best quality." : "2.27M params · 33.46 dB · about 1.3× faster than the teacher."}</p>
            </div>
            <div>
              <span className="field-label">LONGEST SIDE</span>
              <div className="seg" role="group" aria-label="Longest side in pixels">
                {[480, 640, 720, 1280].map((s) => (
                  <button key={s} type="button" aria-pressed={side === s} onClick={() => setSide(s)}>{s}px</button>
                ))}
              </div>
              <p className="hint">Larger frames look sharper and take longer.</p>
            </div>
            <div>
              <span className="field-label">USE THE FIRST</span>
              <div className="seg" role="group" aria-label="Seconds of video to use">
                {[5, 10, 20, 30].map((s) => (
                  <button key={s} type="button" aria-pressed={secs === s} onClick={() => setSecs(s)}>{s} s</button>
                ))}
              </div>
              <p className="hint">The whole clip is held in memory, so keep it short. Audio is not kept.</p>
            </div>
            <button className="cta" type="button" onClick={start} disabled={!file || busy}>
              {busy ? "Working…" : "Improve it"}
            </button>
          </div>
        </Reveal>
      </div>

      {err ? <div className="err" role="alert">{err}</div> : null}

      {busy && job ? (
        <div className="panel work" aria-live="polite">
          <LiveOrb size={132} theme="light" />
          <div>
            <p className="work-msg">{STAGES[job.status]}</p>
            <div className="work-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(job.progress * 100)}>
              <i style={{ width: `${Math.max(3, Math.round(job.progress * 100))}%` }} />
            </div>
            <div className="work-meta">
              <span>{job.n_in ? `${job.n_in} frames in · ${job.size?.join("×")}` : job.name}</span>
              <span>{Math.round(job.progress * 100)}%</span>
            </div>
          </div>
        </div>
      ) : null}

      {job?.status === "done" ? <Result job={job} inRef={inRef} outRef={outRef} resultRef={resultRef} /> : null}
    </>
  )
}

/**
 * Plays the before/after pair like a GIF: muted, on a loop, in step. Each loop waits for both
 * clips to end (their lengths differ by a frame or so) and restarts them together, so they never drift.
 * Under reduced motion they start paused.
 */
function useLoopedPair(inRef: React.RefObject<HTMLVideoElement>, outRef: React.RefObject<HTMLVideoElement>) {
  const [playing, setPlaying] = React.useState(false)
  const playingRef = React.useRef(false)
  const restart = React.useCallback(() => {
    for (const v of [inRef.current, outRef.current]) {
      if (!v) continue
      v.currentTime = 0
      void v.play().catch(() => {})
    }
    playingRef.current = true
    setPlaying(true)
  }, [inRef, outRef])
  const toggle = React.useCallback(() => {
    const vs = [inRef.current, outRef.current].filter(Boolean) as HTMLVideoElement[]
    if (playingRef.current) vs.forEach((v) => v.pause())
    else vs.forEach((v) => void v.play().catch(() => {}))
    playingRef.current = !playingRef.current
    setPlaying(playingRef.current)
  }, [inRef, outRef])
  React.useEffect(() => {
    const a = inRef.current, b = outRef.current
    if (!a || !b) return
    const ended = new Set<EventTarget>()
    let wait = 0
    const onEnd = (e: Event) => {
      ended.add(e.target!)
      window.clearTimeout(wait)
      // both done -> loop together; if the other never ends (failed to load), loop anyway
      if (ended.size >= 2) { ended.clear(); restart() }
      else wait = window.setTimeout(() => { ended.clear(); restart() }, 1500)
    }
    let ready = 0
    const onReady = () => {
      ready += 1
      if (ready === 2 && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) restart()
    }
    for (const v of [a, b]) {
      v.addEventListener("ended", onEnd)
      if (v.readyState >= 3) onReady()
      else v.addEventListener("canplaythrough", onReady, { once: true })
    }
    return () => {
      window.clearTimeout(wait)
      for (const v of [a, b]) {
        v.removeEventListener("ended", onEnd)
        v.removeEventListener("canplaythrough", onReady)
      }
    }
  }, [inRef, outRef, restart])
  return { playing, restart, toggle }
}

function Result({ job, inRef, outRef, resultRef }: {
  job: Job
  inRef: React.RefObject<HTMLVideoElement>
  outRef: React.RefObject<HTMLVideoElement>
  resultRef: React.RefObject<HTMLDivElement>
}) {
  const tip = useTip()
  const loop = useLoopedPair(inRef, outRef)
  const log = job.log || []
  const kinds = log.map(kindOf)
  const counts = kinds.reduce((m, k) => ({ ...m, [k]: (m[k] || 0) + 1 }), {} as Record<Kind, number>)
  const ar = job.size ? `${job.size[0]} / ${job.size[1]}` : "16 / 9"
  const s = job.summary
  const base = `/api/jobs/${job.id}`

  return (
    <div className="result" ref={resultRef} style={{ scrollMarginTop: 24 }}>
      <Typewriter text={`Chapter IV, page two. ${fmt(job.n_in)} frames went in; ${fmt(job.n_out)} came out at ${fmt(job.fps_out, 1)} fps.`} />

      <div className="compare">
        <Reveal tilt={-1}>
          <div className="panel vid" style={{ ["--ar" as string]: ar }}>
            <span className="tag">Before</span>
            <video ref={inRef} src={`${base}/input.mp4`} muted playsInline preload="auto" onClick={loop.toggle} />
            <div className="vid-bar"><b>Input</b><span>{fmt(job.fps_in, 1)} fps · {fmt(job.n_in)} frames</span></div>
          </div>
        </Reveal>
        <Reveal tilt={1} delay={0.1}>
          <div className="panel vid" style={{ ["--ar" as string]: ar }}>
            <span className="tag tag-red">After</span>
            <video ref={outRef} src={`${base}/output.mp4`} muted playsInline preload="auto" onClick={loop.toggle} />
            <div className="vid-bar"><b>Improved</b><span>{fmt(job.fps_out, 1)} fps · {fmt(job.n_out)} frames</span></div>
          </div>
        </Reveal>
      </div>

      <div className="actions">
        <button className="cta" type="button" onClick={loop.toggle} aria-pressed={loop.playing}>{loop.playing ? "Pause both" : "Play both"}</button>
        <button className="ghost-btn" type="button" onClick={loop.restart}>Restart in sync</button>
        <a className="ghost-btn" href={`${base}/output.mp4`} download>Download improved video</a>
        <a className="ghost-btn" href={`${base}/decisions.csv`} download>Download decision log (CSV)</a>
      </div>

      <div className="tiles">
        {[
          ["FRAME RATE", `${fmt(job.fps_in, 0)}→${fmt(job.fps_out, 0)}`, "frames per second", null],
          ["NEW FRAMES", fmt(s?.inserted), "generated and inserted", KIND.generated.bg],
          ["REPAIRED", fmt(s?.repaired), "frozen / glitched inputs fixed", KIND.repaired.bg],
          ["FLAGGED", fmt(s?.flagged), "marked for a human look", KIND.flagged.bg],
          ["NOT INSERTED", fmt(s?.not_inserted), "too uncertain to trust", KIND.dropped.bg],
          ["TIME", `${fmt(job.seconds, 1)}s`, `${job.model === "full" ? "full" : "slim"} student`, null],
        ].map(([k, v, sub, sw], i) => (
          <Reveal key={k as string} delay={i * 0.06} tilt={i % 2 ? 0.8 : -0.8}>
            <div className="panel tile">
              <span className="tile-k">{sw ? <i className="sw" style={{ background: sw as string }} /> : null}{k}</span>
              <span className="tile-v">{v}</span>
              <span className="tile-s">{sub}</span>
            </div>
          </Reveal>
        ))}
      </div>

      <Reveal>
        <div className="panel strip-wrap">
          <div className="card-head">
            <h3 className="card-title">Every output frame, in order</h3>
            <span className="small muted">{fmt(log.length)} frames</span>
          </div>
          <div className="strip" role="img" aria-label={`Decision for each of ${log.length} output frames`}>
            {log.map((r, i) => {
              const k = kinds[i]
              return (
                <span
                  key={i}
                  style={{ background: KIND[k].bg }}
                  {...tip(`Frame ${r.out_frame} · ${KIND[k].label}`, [
                    r.src,
                    r.qc ? `QC: ${r.qc}${r.qc_conf != null ? ` (${r.qc_conf})` : ""}` : "",
                    r.u != null ? `uncertainty u = ${r.u}` : "",
                    r.action,
                  ].filter(Boolean))}
                />
              )
            })}
          </div>
          <div className="legend">
            {(Object.keys(KIND) as Kind[]).map((k) => (
              <span key={k}><i className="sw" style={{ background: KIND[k].bg }} />{KIND[k].label} · {fmt(counts[k] || 0)}</span>
            ))}
          </div>
        </div>
      </Reveal>

      <details className="panel log">
        <summary><span>Read the full decision log</span><span className="muted">{fmt(log.length)} rows ▾</span></summary>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th className="num">OUT</th><th>TYPE</th><th>SOURCE</th><th>QC</th><th className="num">QC CONF</th><th className="num">U</th><th>ACTION</th></tr>
            </thead>
            <tbody>
              {log.map((r, i) => (
                <tr key={i}>
                  <td className="num">{r.out_frame}</td>
                  <td><i className="sw" style={{ background: KIND[kinds[i]].bg, marginRight: 8, verticalAlign: -2 }} />{r.type}</td>
                  <td>{r.src}</td>
                  <td>{r.qc ?? ""}</td>
                  <td className="num">{r.qc_conf ?? ""}</td>
                  <td className="num">{r.u ?? ""}</td>
                  <td className="wrap">{r.action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}
