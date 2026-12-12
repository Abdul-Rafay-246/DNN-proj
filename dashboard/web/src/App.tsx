import * as React from "react"
import { InkwellScrollComic, IMG } from "./components/InkwellScrollComic"
import { Preloader } from "./components/Preloader"
import { Studio } from "./components/Studio"
import { DataStats } from "./components/DataStats"
import { TipProvider, Typewriter } from "./lib/ink"
import type { Stats } from "./types"

const COMIC_IMAGES = ["panel-walk.webp", "inset-hand.webp", "panel-face.webp", "moon.webp", "panel-steps.webp", "inset-boot.webp"]
const MIN_SHOW_MS = 1800

/** Loads the stats and the comic's panels while the orb waits; reports 0..1. */
function useBoot() {
  const [stats, setStats] = React.useState<Stats | null>(null)
  const [progress, setProgress] = React.useState(0)
  const [ready, setReady] = React.useState(false)
  React.useEffect(() => {
    let alive = true
    let done = 0
    const total = COMIC_IMAGES.length + 2
    const step = () => { done += 1; if (alive) setProgress(done / total) }
    const t0 = performance.now()
    const img = (src: string) => new Promise<void>((res) => {
      const i = new Image()
      i.onload = i.onerror = () => { step(); res() }
      i.src = IMG + src
    })
    const statsP = fetch("/api/stats").then((r) => (r.ok ? r.json() : null)).catch(() => null)
      .then((s) => { if (alive) setStats(s); step() })
    const fontsP = (document.fonts?.ready ?? Promise.resolve()).then(step)
    const timeout = new Promise((r) => setTimeout(r, 8000))
    Promise.race([Promise.all([statsP, fontsP, ...COMIC_IMAGES.map(img)]), timeout]).then(() => {
      const wait = Math.max(0, MIN_SHOW_MS - (performance.now() - t0))
      setTimeout(() => { if (alive) { setProgress(1); setReady(true) } }, wait)
    })
    return () => { alive = false }
  }, [])
  return { stats, progress, ready }
}

export default function App() {
  const { stats, progress, ready } = useBoot()
  const line = progress < 0.35 ? "Sharpening the pencils…" : progress < 0.8 ? "Inking the key frames…" : "Drawing the in-betweens…"
  return (
    <TipProvider>
      <Preloader done={ready} progress={progress} line={line} />
      <InkwellScrollComic height="100svh" />

      <main className="dash">
        <div className="grain" />
        <div className="wrap">
          <section id="studio" className="chapter" aria-labelledby="studio-title">
            <header className="ch-head">
              <div>
                <span className="ch-kicker">Ch. IV / VI</span>
                <h2 id="studio-title" className="ch-title">The Studio</h2>
              </div>
              <p className="ch-aside">Give it a low-FPS anime clip. It draws a new frame between every pair, doubling the frame rate for smoother action, pans and transitions, while the original drawings stay as they were. Every choice it makes is written down.</p>
            </header>
            <div style={{ marginBottom: 24 }}>
              <Typewriter text="Chapter IV. Drop a stuttering scene on the page. It comes back with twice the frames." />
            </div>
            <Studio />
          </section>

          <section id="data" className="chapter" aria-labelledby="data-title">
            <header className="ch-head">
              <div>
                <span className="ch-kicker">Ch. V / VI</span>
                <h2 id="data-title" className="ch-title">What it learned from</h2>
              </div>
              <p className="ch-aside">The training and testing data behind the interpolation model, and how it did on each test set, including fast-motion sets like the action scenes that make limited animation stutter. Every number here is read from this repository's results folder.</p>
            </header>
            <div style={{ marginBottom: 24 }}>
              <Typewriter text="Chapter V. Fourteen thousand short clips, three frames at a time: learning what goes in between." />
            </div>
            <DataStats stats={stats} />
          </section>
        </div>

        <footer className="foot">
          <span>Ch. VI / VI · Bridging the Frame Gap: enhancing low-FPS anime animation through deep learning frame interpolation</span>
          <span>Student model: pruned + distilled RIFE · QC: MobileNetV3-Small</span>
        </footer>
      </main>
    </TipProvider>
  )
}
