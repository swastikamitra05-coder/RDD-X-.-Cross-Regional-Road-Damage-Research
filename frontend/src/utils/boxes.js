// Box utilities - mirrors backend/cv/metrics.py so client-side TP/FP/FN
// highlighting uses exactly the same matching rule as the evaluation script.

export function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const inter = iw * ih
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return union > 0 ? inter / union : 0
}

/** Greedy, confidence-ordered, class-aware matching at IoU >= thr. */
export function matchBoxes(preds = [], gts = [], thr = 0.5) {
  const order = [...preds].sort((a, b) => b.confidence - a.confidence)
  const used = new Set()
  const tp = new Set()
  const fp = new Set()
  for (const p of order) {
    let best = null
    let bestIou = thr
    for (const g of gts) {
      if (used.has(g.id) || g.code !== p.code) continue
      const v = iou(p.box, g.box)
      if (v >= bestIou) {
        best = g
        bestIou = v
      }
    }
    if (best) {
      used.add(best.id)
      tp.add(p.id)
    } else fp.add(p.id)
  }
  const fn = new Set(gts.filter((g) => !used.has(g.id)).map((g) => g.id))
  return { tp, fp, fn, matchedGt: used }
}

export const pct = (v, digits = 0) => (v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(digits)}%`)
export const num = (v, digits = 2) => (v === null || v === undefined ? '—' : Number(v).toFixed(digits))
export const ms = (v) => (v === null || v === undefined ? '—' : `${Number(v).toFixed(1)} ms`)
export const mean = (arr) => {
  const xs = arr.filter((x) => typeof x === 'number')
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null
}
