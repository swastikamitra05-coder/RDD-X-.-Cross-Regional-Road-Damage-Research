// Choropleth of the six RDD2022 countries, drawn locally with d3-geo from the
// bundled world-atlas topology (no map tiles or API keys required).
import { useMemo, useState } from 'react'
import { geoNaturalEarth1, geoPath } from 'd3-geo'
import { feature } from 'topojson-client'
import world from 'world-atlas/countries-110m.json'
import { SEQ_RAMP } from '../utils/constants'

const W = 960
const H = 470
const countries = feature(world, world.objects.countries).features.filter((f) => f.properties.name !== 'Antarctica')
const projection = geoNaturalEarth1().fitExtent([[8, 8], [W - 8, H - 8]], { type: 'FeatureCollection', features: countries })
const path = geoPath(projection)

export function rampColor(v, min, max) {
  if (v === null || v === undefined) return '#E4E1DA'
  const t = max > min ? (v - min) / (max - min) : 1
  // use the darker 5 steps so even the minimum stands out from unselected land
  const steps = SEQ_RAMP.slice(2)
  return steps[Math.min(steps.length - 1, Math.max(0, Math.round(t * (steps.length - 1))))]
}

/**
 * items: [{ iso_numeric, name, value, role }]
 */
export default function WorldMap({ items, selected, onSelect, format = (v) => v, metricLabel }) {
  const [hover, setHover] = useState(null)
  const byIso = useMemo(() => Object.fromEntries(items.map((i) => [i.iso_numeric, i])), [items])
  const vals = items.map((i) => i.value).filter((v) => typeof v === 'number')
  const min = Math.min(...vals)
  const max = Math.max(...vals)

  const shapes = useMemo(() => countries.map((f) => ({ id: f.id, name: f.properties.name, d: path(f), c: path.centroid(f) })), [])

  return (
    <div style={{ position: 'relative' }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`World map coloured by ${metricLabel}`}>
        <rect width={W} height={H} fill="#EEF1F6" rx="16" />
        {shapes.map((s) => {
          const item = byIso[s.id]
          if (!item) return <path key={s.id || s.name} d={s.d} fill="#E4E1DA" stroke="#F5F3EE" strokeWidth="0.6" />
          return null
        })}
        {shapes.filter((s) => byIso[s.id]).map((s) => {
          const item = byIso[s.id]
          const isSel = selected === item.name
          return (
            <path
              key={s.id}
              d={s.d}
              fill={rampColor(item.value, min, max)}
              stroke={isSel ? '#1B2C52' : '#ffffff'}
              strokeWidth={isSel ? 2.2 : 1}
              style={{ cursor: 'pointer', transition: 'fill .3s' }}
              tabIndex={0}
              role="button"
              aria-label={`${item.name}: ${metricLabel} ${format(item.value)}`}
              onClick={() => onSelect?.(item.name)}
              onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onSelect?.(item.name))}
              onMouseEnter={() => setHover({ ...item, x: s.c[0], y: s.c[1] })}
              onMouseLeave={() => setHover(null)}
            />
          )
        })}
        {/* role markers */}
        {shapes.filter((s) => byIso[s.id]).map((s) => {
          const item = byIso[s.id]
          let [x, y] = s.c
          if (item.iso_numeric === '840') { x += 20; y += 10 } // contiguous US, not the Alaska-weighted centroid
          if (item.iso_numeric === '578') { x -= 14; y += 22 } // southern Norway
          return (
            <g key={`m-${s.id}`} transform={`translate(${x},${y})`} pointerEvents="none">
              <circle r="5.5" fill={item.role === 'train' ? '#1B2C52' : '#ffffff'} stroke="#1B2C52" strokeWidth="2" />
            </g>
          )
        })}
      </svg>
      {hover && (
        <div className="chart-tooltip" style={{ position: 'absolute', left: `${(hover.x / W) * 100}%`, top: `${(hover.y / H) * 100}%`, transform: 'translate(-50%, calc(-100% - 14px))', pointerEvents: 'none' }}>
          <div className="tt-title">{hover.name}</div>
          <div className="tt-row"><span>{metricLabel}</span><b>{format(hover.value)}</b></div>
          <div className="tt-row"><span>Role</span><b>{hover.role === 'train' ? 'Training country' : 'Unseen country'}</b></div>
        </div>
      )}
      <div className="row-between" style={{ marginTop: 10 }}>
        <div className="legend">
          <span><i style={{ background: '#1B2C52', borderRadius: '50%' }} /> Training country</span>
          <span><i style={{ background: '#fff', border: '2px solid #1B2C52', borderRadius: '50%' }} /> Unseen country</span>
        </div>
        <div className="row small muted" aria-hidden="true">
          <span>{format(min)}</span>
          <div style={{ display: 'flex' }}>
            {SEQ_RAMP.slice(2).map((c) => <span key={c} style={{ width: 22, height: 10, background: c }} />)}
          </div>
          <span>{format(max)}</span>
        </div>
      </div>
    </div>
  )
}
