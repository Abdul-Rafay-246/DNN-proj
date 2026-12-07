import * as React from "react"

/** Adds `is-in` once the element scrolls into view (the comic's slide-in, for dashboard panels). */
export function useReveal<T extends HTMLElement>() {
  const ref = React.useRef<T | null>(null)
  React.useEffect(() => {
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(
      ([e]) => {
        if (e?.isIntersecting) {
          el.classList.add("is-in")
          io.disconnect()
        }
      },
      { threshold: 0.12, rootMargin: "0px 0px -6% 0px" }
    )
    io.observe(el)
    return () => io.disconnect()
  }, [])
  return ref
}

export function Reveal({
  as = "div",
  delay = 0,
  tilt = -1.2,
  className = "",
  style,
  children,
  ...rest
}: {
  as?: keyof JSX.IntrinsicElements
  delay?: number
  tilt?: number
  className?: string
  style?: React.CSSProperties
  children?: React.ReactNode
} & React.HTMLAttributes<HTMLElement>) {
  const ref = useReveal<HTMLElement>()
  const Tag = as as React.ElementType
  return (
    <Tag
      ref={ref}
      className={"reveal " + className}
      style={{ ...style, ["--d" as string]: delay + "s", ["--tilt" as string]: tilt + "deg" }}
      {...rest}
    >
      {children}
    </Tag>
  )
}

/** A typewriter caption, like the comic's: types itself when it scrolls into view. */
export function Typewriter({ text, speed = 28, className = "cap", start }: { text: string; speed?: number; className?: string; start?: boolean }) {
  const ref = React.useRef<HTMLParagraphElement | null>(null)
  const [n, setN] = React.useState(0)
  const [go, setGo] = React.useState(false)
  React.useEffect(() => {
    if (start !== undefined) { setGo(start); return }
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => { if (e?.isIntersecting) { setGo(true); io.disconnect() } }, { threshold: 0.4 })
    io.observe(el)
    return () => io.disconnect()
  }, [start])
  React.useEffect(() => {
    setN(0)
  }, [text])
  React.useEffect(() => {
    if (!go) return
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setN(text.length); return }
    if (n >= text.length) return
    const t = window.setTimeout(() => setN((v) => v + 1), speed)
    return () => window.clearTimeout(t)
  }, [go, n, text, speed])
  const typing = go && n < text.length
  return (
    <p ref={ref} className={"tw " + className}>
      <span className="isc-sr" style={{ position: "absolute", width: 1, height: 1, overflow: "hidden", clip: "rect(0,0,0,0)" }}>{text}</span>
      <span className="ghost" aria-hidden="true">{text}</span>
      <span aria-hidden="true">
        {text.slice(0, n)}
        {typing ? <i className="caret" /> : null}
      </span>
    </p>
  )
}

/** Element width, for charts drawn at their real pixel size. */
export function useWidth<T extends HTMLElement>(fallback = 600) {
  const ref = React.useRef<T | null>(null)
  const [w, setW] = React.useState(fallback)
  React.useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(Math.max(240, el.clientWidth)))
    ro.observe(el)
    setW(Math.max(240, el.clientWidth))
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

type Tip = { x: number; y: number; title: string; lines: string[] } | null
const TipCtx = React.createContext<(t: Tip) => void>(() => {})

/** One shared hover card for every chart mark. */
export function TipProvider({ children }: { children: React.ReactNode }) {
  const [tip, setTip] = React.useState<Tip>(null)
  return (
    <TipCtx.Provider value={setTip}>
      {children}
      {tip ? (
        <div className="tip" style={{ left: tip.x, top: tip.y }} role="status">
          <b>{tip.title}</b>
          {tip.lines.map((l, i) => <div key={i}>{l}</div>)}
        </div>
      ) : null}
    </TipCtx.Provider>
  )
}

/** Props that make an element show the hover card. */
export function useTip() {
  const set = React.useContext(TipCtx)
  return React.useCallback(
    (title: string, lines: string[]) => ({
      onMouseMove: (e: React.MouseEvent) => set({ x: e.clientX, y: e.clientY, title, lines }),
      onMouseLeave: () => set(null),
      onFocus: (e: React.FocusEvent) => {
        const r = (e.target as Element).getBoundingClientRect()
        set({ x: r.right, y: r.top, title, lines })
      },
      onBlur: () => set(null),
    }),
    [set]
  )
}

export const fmt = (n: number | null | undefined, d = 0) =>
  n === null || n === undefined || Number.isNaN(n) ? "–" : n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })
