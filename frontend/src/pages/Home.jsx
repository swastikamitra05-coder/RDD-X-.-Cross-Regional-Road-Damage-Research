import { Fragment, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { useDataset } from '../api/client'
import { DEMO_ONLY, sampleUrl } from '../api/demo'
import AnnotatedImage from '../components/AnnotatedImage'
import CompareSlider from '../components/CompareSlider'
import { useStatus } from '../components/StatusContext'
import { CountUp, EmptyState, Icon, Loading, Reveal, Segmented, SourceBadge, SPRING, useTilt } from '../components/ui'
import { CLASS_META, FAILURE_TYPES, SIZE_META, SIZES } from '../utils/constants'

// Annotation palette from the Soft Precision reference: small defects share a
// warm highlight with a dashed halo, so RQ2's focus is visible at a glance.
const HERO_COLORS = { D20: '#F4C56B', D00: '#9CC6FF', D10: '#9CC6FF', D40: '#F4C56B', small: '#FF8F5E' }
const FALLBACK_HERO = {
  image: sampleUrl('/static/samples/sample_urban.jpg'), width: 960, height: 600,
  ground_truth: [
    { id: 'g0', code: 'D20', box: [250, 470, 470, 580], size_bucket: 'large' },
    { id: 'g1', code: 'D00', box: [556, 326, 613, 434], size_bucket: 'medium' },
    { id: 'g2', code: 'D10', box: [467, 201, 498, 218], size_bucket: 'small' },
    { id: 'g3', code: 'D40', box: [531, 232, 559, 244], size_bucket: 'small' },
  ],
}

function HeroOverlay({ sample }) {
  const { width: W, height: H, ground_truth: gt } = sample
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
      {gt.map((g) => {
        const [x1, y1, x2, y2] = g.box
        const small = g.size_bucket === 'small'
        const c = small ? HERO_COLORS.small : HERO_COLORS[g.code] || '#9CC6FF'
        const label = `${g.code} ${small ? '· small' : CLASS_META[g.code]?.short || ''}`
        const lw = label.length * 13 + 24
        const lx = Math.min(Math.max(0, x2 + 60 > W ? x1 - lw - 10 : x2 + 12), W - lw)
        const ly = small ? y2 + 14 : Math.max(0, y1 - 38)
        return (
          <g key={g.id}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx="5" fill="none" stroke={c} strokeWidth="3.5" strokeLinejoin="round" />
            {small && <circle cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} r={Math.max(x2 - x1, y2 - y1) * 0.9 + 10} fill="none" stroke={c} strokeWidth="2" strokeDasharray="4 6" opacity=".9" />}
            <rect x={small ? lx : x1} y={ly} width={lw} height="30" rx="8" fill={c} />
            <text x={(small ? lx : x1) + 12} y={ly + 21} fill="#14213D" fontFamily="DM Mono, monospace" fontSize="21" fontWeight="500">{label}</text>
          </g>
        )
      })}
    </svg>
  )
}

function HeroFigure() {
  const samples = useDataset('samples')
  const tilt = useTilt(2.5)
  const sample = samples.data?.data?.find((s) => s.id === 'urban') || FALLBACK_HERO
  return (
    <Reveal delay={0.2}>
      <figure className="figure-card tilt" ref={tilt} style={{ margin: 0 }}>
        <CompareSlider
          sweep
          before={<AnnotatedImage src={sample.image} width={sample.width} height={sample.height} alt="Synthetic urban road scene with several surface defects" />}
          after={
            <div className="annot">
              <img src={sample.image} alt="" draggable={false} />
              <HeroOverlay sample={sample} />
            </div>
          }
        />
        <figcaption className="annot-caption">
          <span><strong>Synthetic sample</strong> · illustrative annotations</span>
          <span className="keys">
            <span><i style={{ background: HERO_COLORS.D20 }} />Large</span>
            <span><i style={{ background: HERO_COLORS.D00 }} />Medium</span>
            <span><i style={{ background: HERO_COLORS.small }} />Small</span>
          </span>
        </figcaption>
      </figure>
    </Reveal>
  )
}

// The Reveal wrapper is the grid item (it carries the span); the Link is the tile.
const SPAN = { 't-lab': 'span-2', 't-wide': 'span-2', 't-fail': 'span-2x2' }
function ToolTile({ to, className = '', delay = 0, children }) {
  const tilt = useTilt(3.5)
  return (
    <Reveal delay={delay} className={`bento-cell ${SPAN[className] || ''}`}>
      <Link to={to} ref={tilt} className={`tool tilt ${className}`}>
        {children}
      </Link>
    </Reveal>
  )
}

function Tools() {
  const failures = useDataset('failures')
  const countries = useDataset('countries')
  const examples = (failures.data?.data || []).slice(0, 4)
  const protocol = countries.data?.data?.protocol
  return (
    <div className="bento">
      <ToolTile to="/lab" className="t-lab">
        <span className="idx">01 · Detection Lab</span>
        <div><h3>AI Detection Lab</h3><p>{DEMO_ONLY ? 'Open a synthetic road scene and inspect its example boxes, each with a confidence and size class.' : 'Upload a road image, apply scale-aware preprocessing and inspect every box with its confidence and size class.'}</p></div>
        <span className="go">Open lab</span>
      </ToolTile>
      <ToolTile to="/failures" className="t-fail" delay={0.06}>
        <span className="badge">Signature feature</span>
        <div>
          <span className="idx">02 · Failure Gallery</span>
          <h3 style={{ marginTop: 10 }}>Failure Gallery</h3>
          <p>Every false positive and false negative, explained, so mistakes become evidence rather than noise.</p>
        </div>
        {examples.length > 0 && (
          <div className="fails">
            {examples.map((f) => (
              <div key={f.id} className={`fail ${f.type === 'false_positive' ? 'fp' : 'fn'}`}>
                <b>{(FAILURE_TYPES[f.type]?.label || f.type).toUpperCase()}</b>{f.title}
              </div>
            ))}
          </div>
        )}
        <span className="go">Browse failures</span>
      </ToolTile>
      <ToolTile to="/small-damage" delay={0.1}>
        <span className="idx">03</span>
        <div><h3>Small Damage Intelligence</h3><p>Isolate defects by pixel area and see where recall falls away.</p></div>
        <span className="go">Explore</span>
      </ToolTile>
      <ToolTile to="/arena" delay={0.14}>
        <span className="idx">04</span>
        <div><h3>Model Battle Arena</h3><p>Baseline vs scale-aware, on the same image, side by side.</p></div>
        <div className="duel"><i style={{ background: 'var(--base)' }} />vs<i style={{ background: 'var(--scale)' }} /></div>
        <span className="go">Compare</span>
      </ToolTile>
      <ToolTile to="/countries" className="t-wide" delay={0.08}>
        <span className="idx">05</span>
        <div><h3>Cross-Country Comparison</h3><p>Six RDD2022 countries, split into training and unseen regions.</p></div>
        <div className="flags" aria-label="Evaluation split">
          {(protocol?.train_countries || ['Japan', 'India', 'Czech Republic']).map((c) => <span key={c}>{c}</span>)}
          {(protocol?.unseen_countries || ['Norway', 'China', 'United States']).map((c) => <span key={c} className="u">{c} · unseen</span>)}
        </div>
        <span className="go">Compare regions</span>
      </ToolTile>
      <ToolTile to="/experiments" className="t-wide" delay={0.12}>
        <span className="idx">06</span>
        <div><h3>Experiment Playground</h3><p>Every run with its settings, metrics and a plain-language summary, comparable side by side.</p></div>
        <span className="go">Open experiments</span>
      </ToolTile>
    </div>
  )
}

function RecallChart() {
  const sizes = useDataset('size_analysis')
  const [mode, setMode] = useState('recall')
  const [tip, setTip] = useState(null)
  const areaRef = useRef(null)

  const rows = useMemo(() => {
    const models = sizes.data?.data?.models
    if (!models) return null
    const ids = Object.keys(models)
    return SIZES.map((s) => ({ size: s, values: ids.map((m) => ({ id: m, name: models[m].name, recall: models[m].by_size[s].recall })) }))
  }, [sizes.data])

  const val = (r) => (r === null || r === undefined ? null : Math.round((mode === 'recall' ? r : 1 - r) * 100))
  const color = (id) => (id === 'baseline' ? 'var(--base)' : id === 'improved' ? 'var(--scale)' : 'var(--navy)')
  const source = sizes.data?.source

  const showTip = (e, v, size) => {
    const a = areaRef.current.getBoundingClientRect()
    const r = e.currentTarget.getBoundingClientRect()
    setTip({ x: Math.min(Math.max(r.left - a.left + r.width / 2, 70), a.width - 70), y: r.top - a.top, name: v.name, size, value: val(v.recall) })
  }

  return (
    <Reveal className="chart-card">
      <div>
        {source && <SourceBadge source={source} />}
        <h3>Recall by defect size</h3>
        <p className="note">
          {source === 'demo'
            ? 'Placeholder numbers that show how the comparison will be presented. They are not findings, and will be replaced by measured results once a trained model is evaluated.'
            : 'Share of ground-truth defects found in each size bucket, pooled across evaluated countries.'}
        </p>
        <div style={{ marginTop: 26 }}>
          <Segmented label="Chart metric" value={mode} onChange={(m) => { setMode(m); setTip(null) }} options={[{ value: 'recall', label: 'Recall' }, { value: 'missed', label: 'Missed' }]} />
        </div>
        {rows && (
          <div className="legend" style={{ marginTop: 22 }}>
            {rows[0].values.map((v) => <span key={v.id}><i style={{ background: color(v.id) }} />{v.name}</span>)}
          </div>
        )}
        <p className="small" style={{ marginTop: 18 }}><Link to="/small-damage">Full size analysis →</Link></p>
      </div>
      <div>
        {sizes.loading && <Loading height={320} />}
        {sizes.error && <EmptyState title="Chart unavailable" icon="chart">{sizes.error.message}</EmptyState>}
        {rows && (
          <>
            <div className="plot">
              <div className="yax" aria-hidden="true">{[0, 25, 50, 75, 100].map((t) => <span key={t} style={{ bottom: `${t}%` }}>{t === 100 ? '100%' : t}</span>)}</div>
              <div className="area" ref={areaRef} onPointerLeave={() => setTip(null)}>
                {[25, 50, 75, 100].map((t) => <div key={t} className="grid-l" style={{ bottom: `${t}%` }} />)}
                <div className="groups">
                  {rows.map((r) => (
                    <div className="group" key={r.size}>
                      {r.values.map((v, i) => {
                        const h = val(v.recall)
                        return (
                          <motion.div
                            key={v.id}
                            className="vbar"
                            tabIndex={0}
                            style={{ background: color(v.id) }}
                            initial={{ height: '0%' }}
                            whileInView={{ height: `${h ?? 0}%` }}
                            animate={{ height: `${h ?? 0}%` }}
                            viewport={{ once: true, amount: 0.3 }}
                            transition={{ type: 'spring', stiffness: 140, damping: 18, delay: 0.05 * i }}
                            aria-label={`${v.name}, ${SIZE_META[r.size].label} defects: ${h ?? 'no data'}% ${mode}${source === 'demo' ? ' (demonstration data)' : ''}`}
                            onPointerEnter={(e) => showTip(e, v, r.size)}
                            onFocus={(e) => showTip(e, v, r.size)}
                            onBlur={() => setTip(null)}
                          >
                            <span className="v">{h === null ? '—' : `${h}%`}</span>
                          </motion.div>
                        )
                      })}
                    </div>
                  ))}
                </div>
                <AnimatePresence>
                  {tip && (
                    <motion.div
                      className="tip"
                      role="status"
                      initial={{ opacity: 0, scale: 0.96, x: '-50%', y: 'calc(-100% - 6px)' }}
                      animate={{ opacity: 1, scale: 1, x: '-50%', y: 'calc(-100% - 12px)' }}
                      exit={{ opacity: 0, scale: 0.96 }}
                      transition={SPRING}
                      style={{ left: tip.x, top: tip.y }}
                    >
                      <strong>{tip.name}</strong> · {SIZE_META[tip.size].label}<br />
                      <span className="mono">{tip.value ?? '—'}%</span> {mode === 'recall' ? 'recalled' : 'missed'}
                      {source === 'demo' && <span style={{ opacity: 0.6 }}> · demo</span>}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
            <div className="xax">{SIZES.map((s) => <div key={s}>{SIZE_META[s].label}<small>{SIZE_META[s].rule}</small></div>)}</div>
          </>
        )}
      </div>
    </Reveal>
  )
}

const STEPS = [
  { t: 'RDD2022 data', d: 'Per-country splits of road images with Pascal-VOC damage annotations.' },
  { t: 'Scale-aware processing', d: 'OpenCV contrast enhancement, sharpening and image tiling.' },
  { t: 'YOLO detection', d: 'Ultralytics YOLO (PyTorch) predicts damage boxes and classes.' },
  { t: 'Stratified evaluation', d: 'Precision, recall and mAP by country and by object size.' },
  { t: 'Failure analysis', d: 'Errors are reviewed, categorised and explained.' },
]
const OBJECTIVES = [
  'Train YOLO-based detectors on a subset of RDD2022 countries.',
  'Measure performance on held-out data from training and unseen countries.',
  'Stratify every result by defect size: small, medium and large.',
  'Evaluate scale-aware processing as an improvement for small defects.',
  'Catalogue and explain systematic failure modes.',
]
const TECH = [
  ['Detection', 'Ultralytics YOLO · PyTorch'],
  ['Image processing', 'OpenCV: CLAHE, unsharp masking, tiling'],
  ['API', 'Python · FastAPI'],
  ['Dashboard', 'React · Motion · Recharts · d3-geo'],
  ['Evaluation', 'Size- and country-stratified metrics'],
]

export default function Home() {
  const { data: status } = useStatus()
  return (
    <>
      <section className="hero">
        <div className="container">
          <div className="hero-grid">
            <div>
              <Reveal><p className="eyebrow" style={{ margin: 0 }}>Undergraduate research · Computer vision</p></Reveal>
              <Reveal delay={0.06}><h1>Cross-regional generalisation of <em>small</em> road damage detection</h1></Reveal>
              <Reveal delay={0.12}>
                <p className="lead">Road-damage detectors are usually trained and tested on roads from the same country. We study what happens when they meet roads they have never seen, focusing on the small cracks and potholes that are easiest to miss, and whether scale-aware image processing helps.</p>
              </Reveal>
              <Reveal delay={0.18} className="ctas">
                <Link className="btn btn-primary" to="/lab">Open the Detection Lab <Icon name="forward" size={16} className="arrow" /></Link>
                <Link className="btn btn-ghost" to="/methodology">Read the methodology</Link>
              </Reveal>
            </div>
            <HeroFigure />
          </div>

          <Reveal delay={0.1} className="facts" aria-label="RDD2022 dataset facts">
            <div className="fact"><div className="n"><CountUp value={47420} /></div><p>images</p><small>Road photographs, RDD2022</small></div>
            <div className="fact"><div className="n"><CountUp value={55000} suffix="+" /></div><p>damage instances</p><small>Annotated bounding boxes</small></div>
            <div className="fact"><div className="n">6</div><p>countries</p><small>India, Japan, China, Czech Republic, Norway, United States</small></div>
            <div className="fact"><div className="n">4</div><p>classes studied</p><small>{Object.entries(CLASS_META).map(([k, v]) => `${k} ${v.short.toLowerCase()}`).join(' · ')}</small></div>
          </Reveal>
          <p className="src">Dataset figures from the RDD2022 paper (Arya et al., 2022, arXiv:2209.08538).</p>

          {status?.mode === 'demo' && (
            <Reveal className="notice demo" style={{ marginTop: 24 }} role="note">
              <Icon name="flask" />
              <div>
                <strong>{DEMO_ONLY ? 'You are viewing the online demo' : 'Running in demonstration mode'}</strong>
                <p>{DEMO_ONLY
                  ? 'It shows clearly labelled demonstration data and synthetic images. No model has been trained yet, and uploads and live analysis are turned off here.'
                  : 'No trained model is connected yet. Analytics show clearly labelled demonstration data, and the Detection Lab runs real OpenCV preprocessing but never invents predictions for uploaded images.'}</p>
              </div>
            </Reveal>
          )}
        </div>
      </section>

      <section className="block" id="questions">
        <div className="container">
          <Reveal className="head">
            <div><p className="eyebrow">Research questions</p><h2>Three questions, asked carefully.</h2></div>
            <p>Each tool on this platform exists to answer one of these. Nothing here is a result until a trained model is connected and evaluated.</p>
          </Reveal>
          <div className="rqs">
            <Reveal as="article" className="rq"><span className="num">RQ1</span><h3>How much does detection performance drop on countries not used for training?</h3><p>Train on a subset of RDD2022 countries, test on the held-out ones.</p></Reveal>
            <Reveal as="article" className="rq" delay={0.08}><span className="num">RQ2</span><h3>Are small defects disproportionately missed, and does this worsen across regions?</h3><p>Recall broken down by box size, in-region versus unseen region.</p></Reveal>
            <Reveal as="article" className="rq" delay={0.16}><span className="num">RQ3</span><h3>Does scale-aware processing improve small-defect recall?</h3><p>Contrast enhancement and tiled inference, compared against a plain baseline.</p></Reveal>
          </div>
        </div>
      </section>

      <section className="block" id="tools">
        <div className="container">
          <Reveal className="head">
            <div><p className="eyebrow">Research tools</p><h2>Six instruments for one question: what gets missed, and why.</h2></div>
          </Reveal>
          <Tools />
        </div>
      </section>

      <section className="block" id="chart">
        <div className="container"><RecallChart /></div>
      </section>

      <section className="block" id="how">
        <div className="container">
          <Reveal className="head">
            <div><p className="eyebrow">How the system works</p><h2>From road image to research evidence.</h2></div>
            <p>The same inference code runs in the Detection Lab and in the evaluation pipeline, so what you see is what was measured.</p>
          </Reveal>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))' }}>
            {STEPS.map((s, i) => (
              <Reveal key={s.t} className="rq" delay={0.05 * i} style={{ padding: 24 }}>
                <span className="num">{String(i + 1).padStart(2, '0')}</span>
                <h3 style={{ fontSize: 19, margin: '18px 0 8px' }}>{s.t}</h3>
                <p>{s.d}</p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="block">
        <div className="container grid grid-2">
          <Reveal className="card" style={{ padding: 32 }}>
            <p className="eyebrow">Objectives</p>
            <h3 style={{ fontSize: 26, marginBottom: 18 }}>What we set out to do</h3>
            <ol style={{ margin: 0, paddingLeft: 0, listStyle: 'none', display: 'grid', gap: 12 }}>
              {OBJECTIVES.map((o, i) => (
                <li key={o} className="row" style={{ alignItems: 'flex-start', flexWrap: 'nowrap', color: 'var(--ink-2)' }}>
                  <span className="num-chip" style={{ flex: 'none', padding: '6px 8px', fontSize: 12 }}>{i + 1}</span>{o}
                </li>
              ))}
            </ol>
          </Reveal>
          <Reveal className="card" delay={0.08} style={{ padding: 32 }}>
            <p className="eyebrow">Technology</p>
            <h3 style={{ fontSize: 26, marginBottom: 18 }}>Built with</h3>
            <dl className="kv" style={{ gap: '12px 16px' }}>
              {TECH.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}
            </dl>
            <p className="small muted" style={{ margin: '20px 0 0' }}>
              System status: {status ? (status.mode === 'model' ? 'trained model connected.' : 'demonstration mode (no trained model connected).') : 'checking…'}
            </p>
          </Reveal>
        </div>
      </section>
    </>
  )
}
