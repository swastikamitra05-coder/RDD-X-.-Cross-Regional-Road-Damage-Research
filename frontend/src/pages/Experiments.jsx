import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { useDataset } from '../api/client'
import { AsyncBlock, Card, ChartCard, ChartTooltip, DataNotice, EmptyState, LegendItem, PageHeader, Segmented, SimpleTable } from '../components/ui'
import { ms, pct } from '../utils/boxes'
import { METRICS } from '../utils/constants'

// Validated categorical slots, assigned in fixed order to the selected experiments.
const SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600']
const axis = { stroke: 'var(--navy-tint-2)', tickLine: false, tickMargin: 8 }
const MAX_SELECTED = 4
const hasResults = (e) => e.metrics && e.metrics.map50 !== null && e.metrics.map50 !== undefined

export default function Experiments() {
  const exps = useDataset('experiments')
  return (
    <>
      <PageHeader index="06" eyebrow="Research tool" title="Research Experiment Playground"
        lead="Every experiment we run, with its settings and results, explained in plain language. Select experiments to compare them." />
      <div className="container section-tight">
        <AsyncBlock state={exps} label="Loading experiments…">{(payload) => <Playground payload={payload} />}</AsyncBlock>
      </div>
    </>
  )
}

function Playground({ payload }) {
  const all = payload.data || []
  const withResults = all.filter(hasResults)
  const [filter, setFilter] = useState('all')
  const [selected, setSelected] = useState(() => (withResults.length >= 2 ? [withResults[0].id, withResults[withResults.length - 1].id] : withResults.map((e) => e.id)))
  const [focus, setFocus] = useState(withResults[withResults.length - 1]?.id || all[0]?.id)

  const shown = all.filter((e) => filter === 'all' || (filter === 'results' ? hasResults(e) : !hasResults(e)))
  const sel = selected.map((id) => all.find((e) => e.id === id)).filter(Boolean)
  const colorOf = (id) => SLOTS[selected.indexOf(id)] // colour follows the experiment's selection slot

  const toggle = (id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length >= MAX_SELECTED ? s : [...s, id]))
  const keys = ['precision', 'recall', 'map50', 'small_recall']
  const rows = keys.map((k) => ({ metric: METRICS[k].label, ...Object.fromEntries(sel.map((e) => [e.id, e.metrics[k]])) }))
  const scatter = withResults.map((e) => ({ id: e.id, name: e.name, x: e.metrics.inference_ms, y: e.metrics.small_recall }))
  const focused = all.find((e) => e.id === focus)
  const best = useMemo(() => withResults.reduce((b, e) => (!b || (e.metrics.small_recall ?? 0) > (b.metrics.small_recall ?? 0) ? e : b), null), [withResults])

  if (!all.length) return <Card><EmptyState title="No experiments recorded yet">Results will appear here once a trained model has been evaluated.</EmptyState></Card>

  return (
    <div className="stack">
      <DataNotice payload={payload} what="experiment metrics on this page" />

      <Card title="How to read these results" subtitle="A short guide for non-specialist visitors.">
        <div className="grid grid-3">
          {['precision', 'recall', 'small_recall', 'map50', 'inference_ms'].map((k) => (
            <div key={k}><h4 style={{ marginBottom: 2 }}>{METRICS[k].label}</h4><p className="small muted" style={{ margin: 0 }}>{METRICS[k].plain}. {k === 'inference_ms' ? 'Lower is faster.' : 'Higher is better (0–100%).'}</p></div>
          ))}
          <div><h4 style={{ marginBottom: 2 }}>Why trade-offs?</h4><p className="small muted" style={{ margin: 0 }}>Finding more small defects usually costs speed, or adds a few false alarms. The best choice depends on the inspection use-case.</p></div>
        </div>
      </Card>

      <Card title="Experiment registry" subtitle={`Tick up to ${MAX_SELECTED} experiments to compare; click a row for details.`}
        actions={<Segmented label="Filter" value={filter} onChange={setFilter} options={[{ value: 'all', label: `All (${all.length})` }, { value: 'results', label: `With results (${withResults.length})` }, { value: 'planned', label: `Planned (${all.length - withResults.length})` }]} />}>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr><th style={{ width: 36 }}><span className="sr-only">Compare</span></th><th>ID</th><th>Experiment</th><th>Processing</th><th>Inference</th><th className="num">Input</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">mAP@0.5</th><th className="num">Small recall</th><th className="num">Time</th><th>Status</th></tr>
            </thead>
            <tbody>
              {shown.map((e) => (
                <tr key={e.id} className={focus === e.id ? 'selected' : ''} onClick={() => setFocus(e.id)} style={{ cursor: 'pointer' }}>
                  <td onClick={(ev) => ev.stopPropagation()}>
                    <input type="checkbox" aria-label={`Compare ${e.name}`} checked={selected.includes(e.id)} disabled={!hasResults(e) || (!selected.includes(e.id) && selected.length >= MAX_SELECTED)} onChange={() => toggle(e.id)} style={{ accentColor: colorOf(e.id) || 'var(--navy-700)' }} />
                  </td>
                  <td className="mono">{selected.includes(e.id) && <span className="swatch" style={{ background: colorOf(e.id), marginRight: 6 }} />}{e.id}</td>
                  <td style={{ fontWeight: 500 }}>{e.name}{best?.id === e.id && <span className="chip" style={{ marginLeft: 8 }}>best small recall</span>}</td>
                  <td>{e.preprocessing.length ? e.preprocessing.join(', ').toUpperCase() : 'None'}</td>
                  <td className="small">{e.inference}</td>
                  <td className="num">{e.input_size}</td>
                  <td className="num">{pct(e.metrics.precision, 1)}</td>
                  <td className="num">{pct(e.metrics.recall, 1)}</td>
                  <td className="num">{pct(e.metrics.map50, 1)}</td>
                  <td className="num">{pct(e.metrics.small_recall, 1)}</td>
                  <td className="num">{ms(e.metrics.inference_ms)}</td>
                  <td><span className="chip" style={e.status === 'completed' ? { background: 'var(--exp-bg)', color: 'var(--exp)' } : e.status === 'illustrative' ? { background: 'var(--demo-bg)', color: 'var(--demo)' } : {}}>{e.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {focused && (
        <Card title={`${focused.id} · ${focused.name}`} subtitle="Experiment details">
          <div className="grid grid-2-1">
            <div>
              <span className="eyebrow">What this means</span>
              <p style={{ fontSize: '1.05rem' }}>{focused.summary || <em className="muted">No plain-language summary yet.</em>}</p>
              {focused.notes && <p className="small muted">{focused.notes}</p>}
            </div>
            <dl className="kv">
              <dt>Model</dt><dd>{focused.model}</dd>
              <dt>Preprocessing</dt><dd>{focused.preprocessing.length ? focused.preprocessing.join(', ').toUpperCase() : 'None'}</dd>
              <dt>Inference</dt><dd>{focused.inference}</dd>
              <dt>Input size</dt><dd>{focused.input_size}px</dd>
              <dt>Epochs / batch</dt><dd>{focused.epochs ?? '—'} / {focused.batch ?? '—'}</dd>
              <dt>Train countries</dt><dd>{focused.train_countries.join(', ')}</dd>
              <dt>Evaluation</dt><dd>{focused.eval_split}</dd>
            </dl>
          </div>
        </Card>
      )}

      <div className="grid grid-2">
        <ChartCard title="Compare selected experiments" subtitle="Detection metrics on the evaluation set." source={payload.source}
          legend={sel.map((e) => <LegendItem key={e.id} color={colorOf(e.id)}>{e.id} · {e.name}</LegendItem>)}
          table={<SimpleTable columns={[{ key: 'metric', label: 'Metric' }, ...sel.map((e) => ({ key: e.id, label: e.name, num: true, render: (r) => pct(r[e.id], 1) }))]} rows={rows} />}>
          {sel.length === 0 ? <EmptyState title="Nothing selected">Tick experiments in the registry to compare them.</EmptyState> : (
            <div className="chart-box">
              <ResponsiveContainer>
                <BarChart data={rows} barGap={2} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#D9E1EE" strokeDasharray="3 4" />
                  <XAxis dataKey="metric" {...axis} tick={{ fontSize: 11 }} interval={0} />
                  <YAxis domain={[0, 1]} tickFormatter={(v) => pct(v)} {...axis} axisLine={false} />
                  <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => pct(v, 1)} />} />
                  {sel.map((e) => <Bar isAnimationActive={false} key={e.id} dataKey={e.id} name={`${e.id} · ${e.name}`} fill={colorOf(e.id)} radius={[10, 10, 3, 3]} maxBarSize={26} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </ChartCard>

        <ChartCard title="Accuracy vs. speed" subtitle="Small-object recall against inference time per image. Up and to the left is better." source={payload.source}
          table={<SimpleTable columns={[{ key: 'id', label: 'ID' }, { key: 'name', label: 'Experiment' }, { key: 'y', label: 'Small recall', num: true, render: (r) => pct(r.y, 1) }, { key: 'x', label: 'Time', num: true, render: (r) => ms(r.x) }]} rows={scatter} />}>
          {scatter.length === 0 ? <EmptyState title="No results yet" /> : (
            <div className="chart-box">
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 16, right: 24, left: -8, bottom: 8 }}>
                  <CartesianGrid stroke="#D9E1EE" strokeDasharray="3 4" />
                  <XAxis type="number" dataKey="x" name="Inference time" unit=" ms" {...axis} domain={[0, 'auto']} />
                  <YAxis type="number" dataKey="y" name="Small recall" tickFormatter={(v) => pct(v)} {...axis} domain={[0, 'auto']} />
                  <ZAxis range={[90, 90]} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload: p }) => active && p?.length ? (
                    <div className="chart-tooltip"><div className="tt-title">{p[0].payload.id} · {p[0].payload.name}</div>
                      <div className="tt-row"><span>Small recall</span><b>{pct(p[0].payload.y, 1)}</b></div>
                      <div className="tt-row"><span>Time</span><b>{ms(p[0].payload.x)}</b></div></div>) : null} />
                  <Scatter isAnimationActive={false} data={scatter} fill="#2370cd" stroke="#fff" strokeWidth={2}>
                    <LabelList dataKey="id" position="top" offset={10} style={{ fontSize: 11, fill: 'var(--ink-2)', fontWeight: 600 }} />
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          )}
        </ChartCard>
      </div>
    </div>
  )
}
