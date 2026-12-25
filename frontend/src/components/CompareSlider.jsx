// Before/after comparison (Soft Precision style): the "after" layer is revealed
// from the handle rightwards. An invisible full-size range input drives it, so
// it works with mouse, touch and keyboard. Optional one-off intro sweep.
import { useEffect, useId, useState } from 'react'
import { animate, useReducedMotion } from 'motion/react'

export default function CompareSlider({ before, after, beforeLabel = 'Original', afterLabel = 'Annotated', initial = 50, sweep = false }) {
  const reduce = useReducedMotion()
  const [pos, setPos] = useState(sweep && !reduce ? 82 : initial)
  const id = useId()

  useEffect(() => {
    if (!sweep || reduce) return
    let ctrl
    const t = setTimeout(() => {
      ctrl = animate(82, initial, { duration: 1.4, ease: [0.25, 1, 0.5, 1], onUpdate: setPos })
    }, 700)
    return () => {
      clearTimeout(t)
      ctrl?.stop()
    }
  }, [sweep, reduce, initial])

  return (
    <div className="compare">
      {before}
      <div className="over" style={{ clipPath: `inset(0 0 0 ${pos}%)` }} aria-hidden="true">{after}</div>
      <div className="compare-handle" style={{ left: `${pos}%` }} aria-hidden="true" />
      <span className="compare-tag" style={{ left: 14 }}>{beforeLabel}</span>
      <span className="compare-tag" style={{ right: 14 }}>{afterLabel}</span>
      <label className="sr-only" htmlFor={id}>Compare {beforeLabel.toLowerCase()} and {afterLabel.toLowerCase()} image</label>
      <input id={id} type="range" min="0" max="100" step="0.5" value={pos} onChange={(e) => setPos(Number(e.target.value))} />
    </div>
  )
}
