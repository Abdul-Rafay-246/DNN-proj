import * as React from "react"
import { LiveOrb } from "./LiveOrb"
import { Typewriter } from "@/lib/ink"

/** Full-page preloader: the ink orb watches while the stats and comic panels arrive. */
export function Preloader({ done, progress, line }: { done: boolean; progress: number; line: string }) {
  const [gone, setGone] = React.useState(false)
  React.useEffect(() => {
    if (!done) return
    const t = window.setTimeout(() => setGone(true), 800)
    return () => window.clearTimeout(t)
  }, [done])
  React.useEffect(() => {
    document.body.style.overflow = done ? "" : "hidden"
    return () => { document.body.style.overflow = "" }
  }, [done])
  if (gone) return null
  return (
    <div className={"pre" + (done ? " is-out" : "")} aria-busy={!done} aria-live="polite">
      <div className="pre-grain" />
      <div className="pre-inner">
        <div className="pre-orb">
          <LiveOrb size={168} theme="light" />
        </div>
        <h1 className="pre-title">Frame Gap</h1>
        <Typewriter className="pre-line" text={line} start speed={34} />
        <div className="pre-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
          <i style={{ width: `${Math.round(progress * 100)}%` }} />
        </div>
      </div>
    </div>
  )
}
