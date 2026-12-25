// Image with an SVG bounding-box overlay. The SVG uses the image's native
// pixel coordinates as its viewBox, so boxes stay aligned at any display size.
import { useState } from 'react'
import { classMeta } from '../utils/constants'

const STYLES = {
  pred: (d) => ({ stroke: classMeta(d.code).color, dash: null }),
  tp: (d) => ({ stroke: classMeta(d.code).color, dash: null }),
  fp: () => ({ stroke: '#ff4d4f', dash: null }),
  gt: () => ({ stroke: '#ffffff', dash: '7 5' }),
  fn: () => ({ stroke: '#ffd23f', dash: '7 5' }),
}

export function boxCaption(d, kind) {
  const name = classMeta(d.code).short
  const conf = typeof d.confidence === 'number' ? ` ${(d.confidence * 100).toFixed(0)}%` : ''
  if (kind === 'fn') return `MISSED · ${name}`
  if (kind === 'fp') return `FALSE · ${name}${conf}`
  if (kind === 'gt') return `GT · ${name}`
  return `${name}${conf}`
}

/**
 * layers: [{ kind: 'pred'|'tp'|'fp'|'gt'|'fn', boxes: [...] }]
 */
export default function AnnotatedImage({ src, width, height, layers = [], showLabels = true, alt = '', onLoad, highlightId }) {
  const [failed, setFailed] = useState(false)
  if (!src || failed) {
    return (
      <div className="annot" style={{ aspectRatio: `${width || 16} / ${height || 10}`, display: 'grid', placeItems: 'center', color: 'var(--muted)', lineHeight: 1.4, fontSize: '.85rem' }}>
        {failed ? 'Image could not be loaded' : 'No image'}
      </div>
    )
  }
  // Stroke scales with image size so boxes look consistent.
  const sw = Math.max(2, (width || 960) / 320)
  const fs = Math.max(12, (width || 960) / 44)
  return (
    <div className="annot">
      <img src={src} alt={alt} onError={() => setFailed(true)} onLoad={onLoad} draggable={false} />
      {width && height && (
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label={`${layers.reduce((n, l) => n + l.boxes.length, 0)} annotated boxes`}>
          {layers.map((layer) =>
            layer.boxes.map((d) => {
              const st = STYLES[layer.kind](d)
              const [x1, y1, x2, y2] = d.box
              const caption = boxCaption(d, layer.kind)
              const tw = caption.length * fs * 0.62 + 16
              const lh = fs + 10
              const above = y1 - lh - 6 > 0
              const hl = highlightId && highlightId === `${layer.kind}:${d.id}`
              return (
                <g key={`${layer.kind}-${d.id}`} opacity={highlightId && !hl ? 0.45 : 1}>
                  <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={sw * 1.5} fill="none" stroke="rgba(20,33,61,.45)" strokeWidth={sw + 2} strokeDasharray={st.dash || undefined} />
                  <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={sw * 1.5} fill={layer.kind === 'fp' ? 'rgba(255,77,79,.10)' : 'none'} stroke={st.stroke} strokeWidth={hl ? sw * 1.8 : sw} strokeLinejoin="round" strokeDasharray={st.dash || undefined} />
                  {showLabels && (
                    <g transform={`translate(${Math.max(0, Math.min(x1, width - tw))}, ${above ? y1 - lh - 6 : y2 + 6})`}>
                      <rect width={tw} height={lh} rx={lh / 3.2} fill={layer.kind === 'gt' ? 'rgba(20,33,61,.82)' : st.stroke} />
                      <text x="8" y={fs + 2} fontSize={fs} className="box-label" fill={layer.kind === 'gt' || layer.kind === 'fp' ? '#fff' : '#0b1220'}>
                        {caption}
                      </text>
                    </g>
                  )}
                </g>
              )
            }),
          )}
        </svg>
      )}
    </div>
  )
}

export function BoxLegend({ kinds }) {
  const items = {
    pred: { color: '#338ced', label: 'Prediction (colour = class)' },
    tp: { color: '#338ced', label: 'Correct detection' },
    fp: { color: '#ff4d4f', label: 'False positive' },
    gt: { color: '#8a94a3', label: 'Ground truth', dashed: true },
    fn: { color: '#d4a106', label: 'Missed (false negative)', dashed: true },
  }
  return (
    <div className="legend">
      {kinds.map((k) => (
        <span key={k}>
          <i style={items[k].dashed ? { background: 'none', border: `2px dashed ${items[k].color}` } : { background: 'none', border: `2px solid ${items[k].color}` }} />
          {items[k].label}
        </span>
      ))}
    </div>
  )
}
