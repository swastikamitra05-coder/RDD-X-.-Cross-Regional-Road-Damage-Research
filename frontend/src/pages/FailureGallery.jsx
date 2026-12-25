import { useCallback, useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useDataset } from '../api/client'
import AnnotatedImage, { BoxLegend } from '../components/AnnotatedImage'
import CompareSlider from '../components/CompareSlider'
import { AsyncBlock, Card, DataNotice, EmptyState, Icon, PageHeader, SourceBadge } from '../components/ui'
import { classMeta, FAILURE_CAUSES, FAILURE_TYPES, MODEL_META, SIZE_META } from '../utils/constants'

function layersFor(c, { gt = true, pred = true } = {}) {
  const hg = new Set(c.highlight?.gt || [])
  const hp = new Set(c.highlight?.pred || [])
  const l = []
  if (gt) {
    l.push({ kind: 'gt', boxes: c.ground_truth.filter((g) => !hg.has(g.id)) })
    l.push({ kind: 'fn', boxes: c.ground_truth.filter((g) => hg.has(g.id)) })
  }
  if (pred) {
    l.push({ kind: 'tp', boxes: c.predictions.filter((p) => !hp.has(p.id)) })
    l.push({ kind: 'fp', boxes: c.predictions.filter((p) => hp.has(p.id)) })
  }
  return l
}

export default function FailureGallery() {
  const failures = useDataset('failures')
  return (
    <>
      <PageHeader index="02" eyebrow="Signature feature" title="Failure Gallery"
        lead="Aggregate metrics tell us how often a model fails. This gallery shows how and why: missed hairline cracks, shadows and road markings mistaken for damage, and more." />
      <div className="container section-tight">
        <AsyncBlock state={failures} label="Loading failure cases…">
          {(payload) => <Gallery payload={payload} />}
        </AsyncBlock>
      </div>
    </>
  )
}

function FilterGroup({ label, options, value, onChange, counts }) {
  return (
    <div>
      <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>{label}</div>
      <div className="row" style={{ gap: 6 }}>
        <button type="button" className="chip filter-chip" aria-pressed={value === 'all'} onClick={() => onChange('all')}>All</button>
        {options.map((o) => (
          <button key={o.value} type="button" className="chip filter-chip" aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
            {o.label} <span style={{ opacity: 0.6 }}>{counts[o.value] ?? 0}</span>
          </button>
        ))}
      </div>
    </div>
  )
}

function Gallery({ payload }) {
  const cases = payload.data || []
  const [params, setParams] = useSearchParams()
  const [type, setType] = useState('all')
  const [cause, setCause] = useState('all')
  const [model, setModel] = useState('all')
  const [country, setCountry] = useState('all')

  const uniq = (key) => [...new Set(cases.map((c) => c[key]).filter(Boolean))]
  const count = (key) => cases.reduce((acc, c) => ((acc[c[key]] = (acc[c[key]] || 0) + 1), acc), {})
  const countries = uniq('country')

  const filtered = useMemo(
    () => cases.filter((c) => (type === 'all' || c.type === type) && (cause === 'all' || c.cause === cause) && (model === 'all' || c.model === model) && (country === 'all' || c.country === country)),
    [cases, type, cause, model, country],
  )
  const openId = params.get('case')
  const openIdx = filtered.findIndex((c) => c.id === openId)
  const open = (id) => setParams(id ? { case: id } : {}, { replace: !id })

  const anyFilter = type !== 'all' || cause !== 'all' || model !== 'all' || country !== 'all'
  const causeCounts = count('cause')
  const maxCause = Math.max(1, ...Object.values(causeCounts))

  return (
    <div className="stack">
      <DataNotice payload={payload} what="failure cases shown here (synthetic road images with illustrative predictions)" />

      <div className="grid grid-2-1">
        <Card title="Filter failures">
          <div className="stack" style={{ '--gap': '14px' }}>
            <FilterGroup label="Error type" value={type} onChange={setType} counts={count('type')}
              options={uniq('type').map((t) => ({ value: t, label: FAILURE_TYPES[t]?.label || t }))} />
            <FilterGroup label="Likely cause" value={cause} onChange={setCause} counts={causeCounts}
              options={uniq('cause').map((t) => ({ value: t, label: FAILURE_CAUSES[t] || t }))} />
            <FilterGroup label="Model" value={model} onChange={setModel} counts={count('model')}
              options={uniq('model').map((t) => ({ value: t, label: MODEL_META[t]?.name || t }))} />
            {countries.length > 0 && (
              <FilterGroup label="Country" value={country} onChange={setCountry} counts={count('country')} options={countries.map((c) => ({ value: c, label: c }))} />
            )}
          </div>
        </Card>
        <Card title="Failures by cause" actions={<SourceBadge source={payload.source} />}>
          {Object.entries(causeCounts).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
            <button key={k} type="button" onClick={() => setCause(cause === k ? 'all' : k)} aria-pressed={cause === k}
              style={{ display: 'block', width: '100%', background: 'none', border: 0, padding: '5px 0', cursor: 'pointer', textAlign: 'left' }}>
              <div className="row-between small"><span style={{ fontWeight: cause === k ? 700 : 400 }}>{FAILURE_CAUSES[k] || k}</span><span className="mono">{v}</span></div>
              <div className="bar-track" style={{ marginTop: 3 }}><div className="bar-fill" style={{ width: `${(v / maxCause) * 100}%`, background: cause === k ? 'var(--accent)' : 'var(--navy-500)' }} /></div>
            </button>
          ))}
        </Card>
      </div>

      <div className="row-between">
        <span className="small muted">{filtered.length} of {cases.length} cases</span>
        {anyFilter && <button type="button" className="btn btn-ghost btn-sm" onClick={() => { setType('all'); setCause('all'); setModel('all'); setCountry('all') }}>Clear filters</button>}
      </div>

      {cases.length === 0 && <Card><EmptyState title="No failure cases yet" icon="gallery">Run <code>scripts/evaluate.py --export-failures 20</code> to collect cases.</EmptyState></Card>}
      {cases.length > 0 && filtered.length === 0 && <Card><EmptyState title="No cases match these filters">Try clearing one of the filters.</EmptyState></Card>}

      <div className="grid grid-3">
        {filtered.map((c) => (
          <button key={c.id} type="button" className="card card-link gallery-card fade-in" style={{ padding: 0, textAlign: 'left', overflow: 'hidden', cursor: 'pointer' }} onClick={() => open(c.id)}>
            <AnnotatedImage src={c.image} width={c.width} height={c.height} layers={layersFor(c)} showLabels={false} alt={c.title} />
            <div style={{ padding: '14px 16px 16px' }}>
              <div className="row" style={{ gap: 6, marginBottom: 8 }}>
                <span className="chip" style={{ background: c.type === 'false_positive' ? 'var(--danger-bg)' : c.type === 'false_negative' ? '#fff6d6' : 'var(--paper-2)' }}>{FAILURE_TYPES[c.type]?.label || c.type}</span>
                <span className="chip">{FAILURE_CAUSES[c.cause] || c.cause}</span>
              </div>
              <h4 style={{ marginBottom: 4, fontFamily: 'var(--font-serif)', fontSize: '1.05rem' }}>{c.title}</h4>
              <p className="small muted" style={{ margin: 0, display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                {c.explanation || 'Cause not yet reviewed by the team.'}
              </p>
            </div>
          </button>
        ))}
      </div>

      {openIdx >= 0 && (
        <CaseModal
          c={filtered[openIdx]}
          index={openIdx}
          total={filtered.length}
          onClose={() => open(null)}
          onNav={(d) => open(filtered[(openIdx + d + filtered.length) % filtered.length].id)}
          source={payload.source}
        />
      )}
    </div>
  )
}

function CaseModal({ c, index, total, onClose, onNav, source }) {
  const [showGt, setShowGt] = useState(true)
  const [showPred, setShowPred] = useState(true)
  const [labels, setLabels] = useState(true)
  const onKey = useCallback((e) => {
    if (e.key === 'Escape') onClose()
    if (e.key === 'ArrowRight') onNav(1)
    if (e.key === 'ArrowLeft') onNav(-1)
  }, [onClose, onNav])
  useEffect(() => {
    document.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
    }
  }, [onKey])

  const hg = new Set(c.highlight?.gt || [])
  const hp = new Set(c.highlight?.pred || [])

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="case-title" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <div className="row" style={{ gap: 6, marginBottom: 4 }}>
              <span className="chip">{FAILURE_TYPES[c.type]?.label || c.type}</span>
              <span className="chip">{FAILURE_CAUSES[c.cause] || c.cause}</span>
              <span className="chip">{MODEL_META[c.model]?.name || c.model}</span>
              {c.country && <span className="chip">{c.country}</span>}
              <SourceBadge source={source} label={source === 'demo' ? 'Synthetic · illustrative' : undefined} />
            </div>
            <h3 id="case-title" style={{ margin: 0 }}>{c.title}</h3>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <span className="small muted">{index + 1} / {total}</span>
            <button className="icon-btn" onClick={() => onNav(-1)} aria-label="Previous case"><Icon name="arrowLeft" /></button>
            <button className="icon-btn" onClick={() => onNav(1)} aria-label="Next case"><Icon name="arrowRight" /></button>
            <button className="icon-btn" onClick={onClose} aria-label="Close"><Icon name="close" /></button>
          </div>
        </div>
        <div className="modal-body">
          <div className="grid grid-2-1" style={{ alignItems: 'start' }}>
            <div>
              <CompareSlider
                before={<AnnotatedImage src={c.image} width={c.width} height={c.height} alt="Original image" />}
                after={<AnnotatedImage src={c.image} width={c.width} height={c.height} layers={layersFor(c, { gt: showGt, pred: showPred })} showLabels={labels} alt="Image with ground truth and predictions" />}
                afterLabel="Annotations"
                initial={35}
              />
              <div className="row-between" style={{ marginTop: 10 }}>
                <BoxLegend kinds={['tp', 'fp', 'gt', 'fn']} />
                <div className="row small" style={{ gap: 14 }}>
                  <label className="row" style={{ gap: 5 }}><input type="checkbox" checked={showGt} onChange={(e) => setShowGt(e.target.checked)} /> Ground truth</label>
                  <label className="row" style={{ gap: 5 }}><input type="checkbox" checked={showPred} onChange={(e) => setShowPred(e.target.checked)} /> Predictions</label>
                  <label className="row" style={{ gap: 5 }}><input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)} /> Labels</label>
                </div>
              </div>
            </div>
            <div className="stack">
              <div>
                <span className="eyebrow">Possible reason</span>
                <p style={{ margin: 0 }}>{c.explanation || <em className="muted">Not yet reviewed. Add an explanation in data/results/failures.json.</em>}</p>
              </div>
              {c.suggested_fix && (
                <div>
                  <span className="eyebrow">What could help</span>
                  <p style={{ margin: 0 }}>{c.suggested_fix}</p>
                </div>
              )}
              <div>
                <span className="eyebrow">Boxes in this image</span>
                <ul style={{ listStyle: 'none', padding: 0, margin: 0 }} className="small">
                  {c.ground_truth.map((g) => (
                    <li key={g.id} className="row-between" style={{ padding: '6px 0', borderBottom: '1px solid var(--line)' }}>
                      <span className="row" style={{ gap: 6 }}><span className="swatch" style={{ background: classMeta(g.code).color }} />GT · {classMeta(g.code).label}</span>
                      <span className={hg.has(g.id) ? '' : 'muted'} style={hg.has(g.id) ? { color: 'var(--accent-ink)', fontWeight: 600 } : {}}>{hg.has(g.id) ? 'Missed' : 'Found'} · {SIZE_META[g.size_bucket]?.label}</span>
                    </li>
                  ))}
                  {c.predictions.map((p) => (
                    <li key={p.id} className="row-between" style={{ padding: '6px 0', borderBottom: '1px solid var(--line)' }}>
                      <span className="row" style={{ gap: 6 }}><span className="swatch" style={{ background: classMeta(p.code).color }} />Pred · {classMeta(p.code).label} {(p.confidence * 100).toFixed(0)}%</span>
                      <span style={hp.has(p.id) ? { color: 'var(--danger)', fontWeight: 600 } : {}} className={hp.has(p.id) ? '' : 'muted'}>{hp.has(p.id) ? 'False' : 'Correct'}</span>
                    </li>
                  ))}
                  {!c.ground_truth.length && !c.predictions.length && <li className="muted">No boxes.</li>}
                </ul>
              </div>
              <p className="small muted" style={{ margin: 0 }}>Drag the slider to compare the raw image with the annotations. Use ← → to browse and Esc to close.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
