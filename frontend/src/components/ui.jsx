// Shared UI building blocks for the "Soft Precision" design system.
import { useEffect, useId, useRef, useState } from 'react'
import { animate, motion, useInView, useReducedMotion } from 'motion/react'
import {
  ArrowLeft, ArrowRight, ArrowUpRight, BookOpen, ChartColumn, ChevronLeft, ChevronRight, CircleCheck, Database,
  FlaskConical, Globe, Images, Info, Menu, ScanLine, Swords, Table, TriangleAlert, Upload, X, ZoomIn,
} from 'lucide-react'

export const SPRING = { type: 'spring', stiffness: 380, damping: 30, mass: 0.9 }
export const EASE = [0.22, 1, 0.36, 1]

/* ---------------- icons ---------------- */
const ICONS = {
  info: Info, flask: FlaskConical, check: CircleCheck, alert: TriangleAlert, database: Database, upload: Upload,
  scan: ScanLine, zoom: ZoomIn, globe: Globe, swords: Swords, gallery: Images, chart: ChartColumn, book: BookOpen,
  close: X, arrowLeft: ChevronLeft, arrowRight: ChevronRight, back: ArrowLeft, forward: ArrowRight, external: ArrowUpRight,
  table: Table, menu: Menu,
}
export function Icon({ name, size = 18, className, strokeWidth = 1.8 }) {
  const C = ICONS[name] || Info
  return <C size={size} strokeWidth={strokeWidth} className={className} aria-hidden="true" />
}

/* ---------------- motion helpers ---------------- */
/** Staggered fade/translate reveal on scroll (mirrors the prototype's .rv). */
export function Reveal({ children, delay = 0, y = 18, as = 'div', className, style, ...rest }) {
  const reduce = useReducedMotion()
  const M = motion[as] || motion.div
  return (
    <M
      className={className}
      style={style}
      initial={reduce ? false : { opacity: 0, y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '0px 0px -8% 0px' }}
      transition={{ opacity: { duration: 0.9, ease: EASE, delay }, y: { ...SPRING, stiffness: 160, damping: 20, delay } }}
      {...rest}
    >
      {children}
    </M>
  )
}

/** Animated number that counts up when scrolled into view. */
export function CountUp({ value, suffix = '', format = (v) => Math.round(v).toLocaleString('en-US'), duration = 1.2 }) {
  const ref = useRef(null)
  const inView = useInView(ref, { once: true })
  const reduce = useReducedMotion()
  const [shown, setShown] = useState(reduce ? value : 0)
  useEffect(() => {
    if (!inView || reduce) return
    const c = animate(0, value, { duration, ease: [0.33, 1, 0.68, 1], onUpdate: setShown })
    return () => c.stop()
  }, [inView, reduce, value, duration])
  return <span ref={ref}>{format(shown)}{shown === value || reduce ? suffix : ''}</span>
}

/** Subtle tilt toward the cursor (fine pointers only, respects reduced motion). */
export function useTilt(max = 3.5) {
  const ref = useRef(null)
  const reduce = useReducedMotion()
  useEffect(() => {
    const el = ref.current
    if (!el || reduce || !window.matchMedia('(hover: hover) and (pointer: fine)').matches) return
    const move = (e) => {
      const r = el.getBoundingClientRect()
      const x = (e.clientX - r.left) / r.width - 0.5
      const y = (e.clientY - r.top) / r.height - 0.5
      el.style.transition = 'transform .15s ease-out, box-shadow .4s'
      el.style.transform = `perspective(1000px) rotateX(${(-y * max).toFixed(2)}deg) rotateY(${(x * max).toFixed(2)}deg) translateY(-4px)`
    }
    const leave = () => {
      el.style.transition = 'transform .7s cubic-bezier(.34,1.4,.64,1), box-shadow .4s'
      el.style.transform = ''
    }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerleave', leave)
    return () => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerleave', leave)
    }
  }, [max, reduce])
  return ref
}

/* ---------------- data-source labelling ---------------- */
const SOURCE = {
  demo: 'Demonstration data',
  experimental: 'Experimental result',
  dataset: 'Computed from RDD2022',
}
export function SourceBadge({ source, label }) {
  const key = source in SOURCE ? source : 'demo'
  return <span className={`source-badge ${key}`} title={SOURCE[key]}>{label || SOURCE[key]}</span>
}

/** Explains what a dataset's numbers are. Rendered near the top of each analytics page. */
export function DataNotice({ payload, what = 'values on this page' }) {
  if (!payload) return null
  if (payload.source === 'demo') {
    return (
      <Reveal className="notice demo" role="note">
        <Icon name="flask" />
        <div>
          <strong>Demonstration data, not research findings</strong>
          <p>
            The {what} are hand-authored illustrations used to demonstrate the platform. They will be replaced
            automatically when the evaluation pipeline writes real results (<code>backend/data/results/</code>).
          </p>
        </div>
      </Reveal>
    )
  }
  return (
    <Reveal className="notice ok" role="note">
      <Icon name="check" />
      <div>
        <strong>{payload.source === 'dataset' ? 'Computed from the RDD2022 dataset' : 'Experimental results'}</strong>
        <p>
          {payload.meta?.description}
          {payload.meta?.generated && <> Generated {new Date(payload.meta.generated).toLocaleString()}.</>}
        </p>
      </div>
    </Reveal>
  )
}

/* ---------------- layout helpers ---------------- */
export function PageHeader({ index, eyebrow, title, lead, children }) {
  return (
    <header className="page-head">
      <div className="container">
        <Reveal className="head-meta">
          {index && <span className="idx-chip">{index}</span>}
          {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        </Reveal>
        <Reveal delay={0.06}><h1>{title}</h1></Reveal>
        {lead && <Reveal delay={0.12}><p className="lead">{lead}</p></Reveal>}
        {children && <Reveal delay={0.18} className="row" style={{ marginTop: 20 }}>{children}</Reveal>}
      </div>
    </header>
  )
}

export function Card({ title, subtitle, actions, children, className = '', reveal = true }) {
  const body = (
    <>
      {(title || actions) && (
        <div className="card-head">
          <div>
            {title && <h3>{title}</h3>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </>
  )
  return reveal ? <Reveal as="section" className={`card ${className}`}>{body}</Reveal> : <section className={`card ${className}`}>{body}</section>
}

/** Segmented control; the active pill slides between options (motion layoutId). */
export function Segmented({ options, value, onChange, label }) {
  const id = useId()
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {value === o.value && <motion.span layoutId={`seg-${id}`} className="seg-pill" transition={{ type: 'spring', stiffness: 420, damping: 32 }} />}
          {o.label}
        </button>
      ))}
    </div>
  )
}

/* ---------------- states ---------------- */
export function Loading({ label = 'Loading…', height }) {
  return (
    <div className="state" style={height ? { minHeight: height, display: 'grid', placeContent: 'center' } : undefined} role="status" aria-live="polite">
      <div className="spinner" />
      {label}
    </div>
  )
}

export function ErrorState({ error, onRetry, title = 'Something went wrong' }) {
  return (
    <motion.div className="notice error" role="alert" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={SPRING}>
      <Icon name="alert" />
      <div>
        <strong>{title}</strong>
        <p>{error?.message || String(error)}</p>
        {onRetry && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={onRetry} style={{ marginTop: 10 }}>
            Try again
          </button>
        )}
      </div>
    </motion.div>
  )
}

export function EmptyState({ title, children, icon = 'info' }) {
  return (
    <div className="state">
      <div className="state-icon"><Icon name={icon} size={22} /></div>
      <h4>{title}</h4>
      <div className="small">{children}</div>
    </div>
  )
}

/** Wraps a page's async dataset: shows loading / error, then renders children(payload). */
export function AsyncBlock({ state, children, label }) {
  if (state.loading) return <Loading label={label} height={240} />
  if (state.error) return <ErrorState error={state.error} onRetry={state.reload} />
  return children(state.data)
}

/* ---------------- charts ---------------- */
export function ChartTooltip({ active, payload, label, format = (v) => v, labelFormat }) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <div className="tt-title">{labelFormat ? labelFormat(label, payload) : label}</div>
      {payload.map((p) => (
        <div className="tt-row" key={p.dataKey}>
          <span>
            <i style={{ background: p.color || p.fill }} />
            {p.name}
          </span>
          <b>{format(p.value, p)}</b>
        </div>
      ))}
    </div>
  )
}

/** Card with a chart and an accessible "view as table" toggle. */
export function ChartCard({ title, subtitle, source, legend, table, children, actions }) {
  const [asTable, setAsTable] = useState(false)
  return (
    <Reveal as="section" className="card">
      <div className="card-head">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
        <div className="row">
          {actions}
          {source && <SourceBadge source={source} />}
          {table && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setAsTable((v) => !v)} aria-pressed={asTable}>
              <Icon name={asTable ? 'chart' : 'table'} size={14} /> {asTable ? 'Chart' : 'Table'}
            </button>
          )}
        </div>
      </div>
      {legend && !asTable && <div className="legend" style={{ marginBottom: 14 }}>{legend}</div>}
      <motion.div key={asTable ? 't' : 'c'} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.35, ease: EASE }}>
        {asTable ? table : children}
      </motion.div>
    </Reveal>
  )
}

export function LegendItem({ color, children, dashed }) {
  return (
    <span>
      <i className={dashed ? 'line' : ''} style={dashed ? { color } : { background: color }} />
      {children}
    </span>
  )
}

export function SimpleTable({ columns, rows, rowKey = (r, i) => i }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>{columns.map((c) => <th key={c.key} className={c.num ? 'num' : ''}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={rowKey(r, i)}>
              {columns.map((c) => <td key={c.key} className={c.num ? 'num' : ''}>{c.render ? c.render(r) : r[c.key]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Shared Recharts props so every chart matches the design system. */
export const chartAxis = { stroke: 'var(--navy-tint-2)', tickLine: false }
export const BAR_RADIUS = [10, 10, 3, 3]
