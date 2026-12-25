import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, sampleToFile, useDataset, useLatestRequest } from '../api/client'
import { DEMO_ONLY } from '../api/demo'
import AnnotatedImage, { BoxLegend } from '../components/AnnotatedImage'
import { useStatus } from '../components/StatusContext'
import { Card, ChartCard, ChartTooltip, EmptyState, ErrorState, Icon, LegendItem, Loading, PageHeader, SimpleTable, SourceBadge } from '../components/ui'
import { matchBoxes, ms, pct } from '../utils/boxes'
import { classMeta, METRICS, MODEL_META, SIZE_META } from '../utils/constants'

const SIDES = ['baseline', 'improved']
const axis = { stroke: 'var(--navy-tint-2)', tickLine: false, tickMargin: 8 }

export default function BattleArena() {
  const status = useStatus()
  const samples = useDataset('samples')
  const experiments = useDataset('experiments')
  const [input, setInput] = useState(null)
  const [conf, setConf] = useState(0.25)
  const [result, setResult] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)
  const fileRef = useRef(null)
  const maxMb = status.data?.upload?.max_mb ?? 10

  const latest = useLatestRequest()
  const confRef = useRef(conf) // always the slider's current value, even inside older callbacks

  const run = async (inp = input, signal) => {
    if (!inp) return
    signal ??= latest.begin()
    const fd = new FormData()
    fd.append('file', inp.file)
    fd.append('confidence', String(confRef.current))
    if (inp.sampleId) fd.append('sample_id', inp.sampleId)
    setRunning(true)
    setError(null)
    try {
      const r = await api.compare(fd, signal)
      if (!signal.aborted) setResult(r)
    } catch (e) {
      if (signal.aborted) return
      setError(e)
      setResult(null)
    } finally {
      if (!signal.aborted) setRunning(false)
    }
  }

  const chooseSample = async (s) => {
    const signal = latest.begin(true)
    try {
      const file = await sampleToFile(s)
      if (signal.aborted) return
      latest.chosen(signal)
      const inp = { file, url: s.image, sampleId: s.id, name: s.title }
      setInput(inp)
      run(inp, signal)
    } catch (e) {
      if (signal.aborted) return
      latest.chosen(signal)
      setError(e)
      setRunning(false)
    }
  }

  const changeConf = (value) => {
    confRef.current = value
    setConf(value)
  }
  // While a new image is still loading, it will use the new value itself. Re-running
  // the previous image here would cancel the visitor's choice.
  const applyConf = (value) => {
    changeConf(value)
    if (!latest.isChoosing()) run()
  }

  const chooseFile = (file) => {
    if (!file || DEMO_ONLY) return
    const ext = file.name.split('.').pop().toLowerCase()
    if (!['jpg', 'jpeg', 'png', 'webp'].includes(ext)) return setError(new Error('Unsupported file type. Please choose a JPG, PNG or WebP image.'))
    if (file.size > maxMb * 1048576) return setError(new Error(`File exceeds the ${maxMb} MB limit.`))
    const inp = { file, url: URL.createObjectURL(file), sampleId: null, name: file.name }
    setInput(inp)
    run(inp)
  }
  useEffect(() => () => input?.url?.startsWith('blob:') && URL.revokeObjectURL(input.url), [input])

  // Pick the first sample automatically so the arena is never empty on arrival.
  const autoRan = useRef(false)
  useEffect(() => {
    if (!autoRan.current && samples.data?.data?.length) {
      autoRan.current = true
      chooseSample(samples.data.data[0])
    }
  }, [samples.data]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <>
      <PageHeader index="04" eyebrow="Research tool" title="Model Battle Arena"
        lead="The baseline and the scale-aware model on exactly the same image. Correct detections, missed defects and false alarms are highlighted against the ground truth." />
      <div className="container section-tight stack">
        <Card>
          <div className="row-between">
            <div className="row">
              {samples.data?.data?.map((s) => (
                <button key={s.id} type="button" className={`btn btn-sm ${input?.sampleId === s.id ? 'btn-dark' : 'btn-ghost'}`} onClick={() => chooseSample(s)}>{s.title}</button>
              ))}
              <button type="button" className="btn btn-sm btn-ghost" disabled={DEMO_ONLY} onClick={() => fileRef.current?.click()}><Icon name="upload" size={14} /> Upload</button>
              <input ref={fileRef} type="file" accept=".jpg,.jpeg,.png,.webp" hidden onChange={(e) => { chooseFile(e.target.files?.[0]); e.target.value = '' }} />
            </div>
            <div className="row" style={{ minWidth: 260 }}>
              <label className="small" htmlFor="arena-conf" style={{ fontWeight: 600 }}>Confidence ≥ <span className="mono">{conf.toFixed(2)}</span></label>
              <input id="arena-conf" type="range" min="0.05" max="0.95" step="0.05" value={conf} style={{ width: 130 }}
                onChange={(e) => changeConf(Number(e.target.value))} onPointerUp={(e) => applyConf(Number(e.currentTarget.value))} onKeyUp={(e) => applyConf(Number(e.currentTarget.value))} />
            </div>
          </div>
          {samples.data?.source === 'demo' && <p className="small muted" style={{ margin: '12px 0 0' }}>Samples are synthetic images with exact ground truth, generated for demonstration.</p>}
          {DEMO_ONLY && <p className="small muted" style={{ margin: '6px 0 0' }}>Uploads are off in this online demo: comparing models on your own photo needs the project's Python server and trained models.</p>}
        </Card>

        {error && <ErrorState error={error} onRetry={input ? () => run() : undefined} />}
        {running && <Card><Loading label={DEMO_ONLY ? 'Loading example boxes…' : 'Running both models…'} height={300} /></Card>}
        {!running && !result && !error && <Card><EmptyState title="Choose an image" icon="swords">{DEMO_ONLY ? 'Select a sample to see an illustrative comparison.' : 'Select a sample or upload an image to compare models.'}</EmptyState></Card>}
        {!running && result && <ArenaResult result={result} input={input} />}

        <AggregateComparison state={experiments} />
      </div>
    </>
  )
}

function ArenaResult({ result, input }) {
  const { image, runs, ground_truth: gt } = result
  const analysis = useMemo(() => {
    if (!runs) return null
    return Object.fromEntries(SIDES.map((s) => {
      const preds = runs[s].detections
      if (!gt) return [s, { preds, m: null }]
      const m = matchBoxes(preds, gt)
      return [s, { preds, m, tp: m.tp.size, fp: m.fp.size, fn: m.fn.size, precision: preds.length ? m.tp.size / preds.length : null, recall: gt.length ? m.tp.size / gt.length : null }]
    }))
  }, [runs, gt])

  if (!runs) {
    return (
      <div className="notice demo"><Icon name="flask" /><div><strong>Comparison unavailable</strong><p>{result.message}</p></div></div>
    )
  }
  const onlyImproved = gt ? gt.filter((g) => analysis.improved.m.matchedGt.has(g.id) && !analysis.baseline.m.matchedGt.has(g.id)) : []
  const onlyBaseline = gt ? gt.filter((g) => analysis.baseline.m.matchedGt.has(g.id) && !analysis.improved.m.matchedGt.has(g.id)) : []

  return (
    <div className="stack fade-in">
      {result.mode === 'demo' ? (
        <div className="notice demo"><Icon name="flask" /><div><strong>Illustrative comparison, not model output</strong><p>{result.message} TP/FP/FN highlighting is computed live from these boxes with the same IoU ≥ 0.5 matching rule used by the evaluation script.</p></div></div>
      ) : (
        <div className="notice ok"><Icon name="check" /><div><strong>Real model outputs</strong><p>{gt ? 'Highlighted against bundled ground truth.' : 'No ground truth is available for uploaded images, so predictions are shown without correctness highlighting.'}</p></div></div>
      )}

      <div className="grid grid-2">
        {SIDES.map((s) => {
          const a = analysis[s]
          const layers = gt
            ? [
                { kind: 'fn', boxes: gt.filter((g) => a.m.fn.has(g.id)) },
                { kind: 'tp', boxes: a.preds.filter((p) => a.m.tp.has(p.id)) },
                { kind: 'fp', boxes: a.preds.filter((p) => a.m.fp.has(p.id)) },
              ]
            : [{ kind: 'pred', boxes: a.preds }]
          return (
            <Card key={s} title={<><span className="swatch" style={{ background: MODEL_META[s].hex, marginRight: 8 }} />{MODEL_META[s].name}</>}
              subtitle={s === 'improved' ? 'CLAHE + tiled inference' : 'Full-image inference'}
              actions={result.illustrative && <SourceBadge source="demo" label="Illustrative" />}>
              <AnnotatedImage src={input.url} width={image.width} height={image.height} layers={layers} alt={`${MODEL_META[s].name} predictions`} />
              <div className="grid grid-4" style={{ gap: 8, marginTop: 14 }}>
                {gt ? (
                  <>
                    <MiniStat label="Correct" value={a.tp} />
                    <MiniStat label="Missed" value={a.fn} tone={a.fn ? 'warn' : ''} />
                    <MiniStat label="False alarms" value={a.fp} tone={a.fp ? 'bad' : ''} />
                    <MiniStat label="Recall (image)" value={pct(a.recall)} />
                  </>
                ) : (
                  <>
                    <MiniStat label="Detections" value={a.preds.length} />
                    <MiniStat label="Small" value={runs[s].summary.by_size.small} />
                    <MiniStat label="Mean conf." value={pct(runs[s].summary.mean_confidence)} />
                    <MiniStat label="Time" value={runs[s].timing ? ms(runs[s].timing.inference_ms) : '—'} />
                  </>
                )}
              </div>
            </Card>
          )
        })}
      </div>
      <BoxLegend kinds={gt ? ['tp', 'fn', 'fp'] : ['pred']} />

      {gt && (
        <div className="grid grid-2">
          <Card title="Found only by the scale-aware model" subtitle="Ground-truth defects the baseline missed.">
            <DefectList items={onlyImproved} empty="No defects were uniquely found by the scale-aware model on this image." />
          </Card>
          <Card title="Found only by the baseline" subtitle="Ground-truth defects the scale-aware model missed.">
            <DefectList items={onlyBaseline} empty="None: the scale-aware model found everything the baseline found." />
          </Card>
        </div>
      )}
    </div>
  )
}

function MiniStat({ label, value, tone }) {
  const color = tone === 'bad' ? 'var(--danger)' : tone === 'warn' ? 'var(--accent-ink)' : 'var(--navy-900)'
  return (
    <div style={{ background: 'var(--paper)', borderRadius: 8, padding: '10px 12px' }}>
      <div className="small muted" style={{ fontSize: '.72rem' }}>{label}</div>
      <div style={{ font: '600 1.2rem var(--font-serif)', color }}>{value}</div>
    </div>
  )
}

function DefectList({ items, empty }) {
  if (!items.length) return <p className="small muted" style={{ margin: 0 }}>{empty}</p>
  return (
    <ul style={{ listStyle: 'none', padding: 0, margin: 0 }}>
      {items.map((g) => {
        const w = Math.round(g.box[2] - g.box[0])
        const h = Math.round(g.box[3] - g.box[1])
        return (
          <li key={g.id} className="row-between" style={{ padding: '8px 0', borderBottom: '1px solid var(--paper-2)' }}>
            <span className="row" style={{ gap: 8 }}><span className="swatch" style={{ background: classMeta(g.code).color }} />{classMeta(g.code).label}</span>
            <span className="small muted">{SIZE_META[g.size_bucket]?.label} · {w}×{h}px</span>
          </li>
        )
      })}
    </ul>
  )
}

function AggregateComparison({ state }) {
  const all = state.data?.data?.filter((e) => e.metrics && e.metrics.map50 !== null) ?? []
  const [a, setA] = useState(null)
  const [b, setB] = useState(null)
  useEffect(() => {
    if (all.length >= 2 && a === null) {
      setA(all[0].id)
      setB(all[all.length - 1].id)
    }
  }, [all.length]) // eslint-disable-line react-hooks/exhaustive-deps

  if (state.loading) return <Card><Loading label="Loading experiment metrics…" /></Card>
  if (state.error) return <ErrorState error={state.error} onRetry={state.reload} />
  if (all.length < 2) return <Card title="Aggregate metrics"><EmptyState title="Not enough completed experiments">At least two evaluated experiments are needed for a comparison.</EmptyState></Card>
  const ea = all.find((e) => e.id === a) || all[0]
  const eb = all.find((e) => e.id === b) || all[1]
  const keys = ['precision', 'recall', 'map50', 'small_recall']
  const rows = keys.map((k) => ({ metric: METRICS[k].label, A: ea.metrics[k], B: eb.metrics[k] }))
  const select = (val, set) => (
    <select className="select" style={{ width: 'auto' }} value={val || ''} onChange={(e) => set(e.target.value)}>
      {all.map((e) => <option key={e.id} value={e.id}>{e.id} · {e.name}</option>)}
    </select>
  )
  return (
    <ChartCard title="Dataset-level comparison" subtitle="Precision, recall and mAP over the whole evaluation set, not just this image."
      source={state.data.source}
      actions={<>{select(a, setA)}<span className="small muted">vs</span>{select(b, setB)}</>}
      legend={<><LegendItem color="#257de0">{ea.id} · {ea.name}</LegendItem><LegendItem color="#f47230">{eb.id} · {eb.name}</LegendItem></>}
      table={<SimpleTable columns={[{ key: 'metric', label: 'Metric' }, { key: 'A', label: ea.name, num: true, render: (r) => (r.time ? ms(r.A) : pct(r.A, 1)) }, { key: 'B', label: eb.name, num: true, render: (r) => (r.time ? ms(r.B) : pct(r.B, 1)) }]}
        rows={[...rows, { metric: 'Inference time', A: ea.metrics.inference_ms, B: eb.metrics.inference_ms, time: true }]} />}>
      <div className="grid grid-2-1">
        <div className="chart-box">
          <ResponsiveContainer>
            <BarChart data={rows} barGap={2} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#D9E1EE" strokeDasharray="3 4" />
              <XAxis dataKey="metric" {...axis} tick={{ fontSize: 11 }} interval={0} />
              <YAxis domain={[0, 1]} tickFormatter={(v) => pct(v)} {...axis} axisLine={false} />
              <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => pct(v, 1)} />} />
              <Bar isAnimationActive={false} dataKey="A" name={ea.name} fill="#257de0" radius={[10, 10, 3, 3]} maxBarSize={36} />
              <Bar isAnimationActive={false} dataKey="B" name={eb.name} fill="#f47230" radius={[10, 10, 3, 3]} maxBarSize={36} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div>
          <h4>Inference time per image</h4>
          {[ea, eb].map((e, i) => {
            const max = Math.max(ea.metrics.inference_ms || 0, eb.metrics.inference_ms || 0) || 1
            return (
              <div key={e.id + i} style={{ marginBottom: 14 }}>
                <div className="row-between small"><span>{e.name}</span><span className="mono">{ms(e.metrics.inference_ms)}</span></div>
                <div className="bar-track" style={{ height: 10, marginTop: 4 }}><div className="bar-fill" style={{ width: `${((e.metrics.inference_ms || 0) / max) * 100}%`, background: i ? '#f47230' : '#257de0' }} /></div>
              </div>
            )
          })}
          <p className="small muted">Shown separately because time and accuracy are on different scales.</p>
        </div>
      </div>
    </ChartCard>
  )
}
