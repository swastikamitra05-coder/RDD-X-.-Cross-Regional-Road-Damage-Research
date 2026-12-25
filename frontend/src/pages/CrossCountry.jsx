import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useDataset } from '../api/client'
import WorldMap from '../components/WorldMap'
import { AsyncBlock, Card, ChartCard, ChartTooltip, DataNotice, EmptyState, Icon, LegendItem, PageHeader, Segmented, SimpleTable, SourceBadge } from '../components/ui'
import { mean, pct } from '../utils/boxes'
import { METRICS, MODEL_META } from '../utils/constants'

const METRIC_KEYS = ['map50', 'precision', 'recall', 'small_recall']
const axis = { stroke: 'var(--navy-tint-2)', tickLine: false, tickMargin: 8 }
const shortName = (c) => (c === 'Czech Republic' ? 'Czechia' : c === 'United States' ? 'USA' : c)

export default function CrossCountry() {
  const countries = useDataset('countries')
  const stats = useDataset('dataset_stats')
  return (
    <>
      <PageHeader index="05" eyebrow="Research tool" title="Cross-Country Comparison"
        lead="How well does a detector trained on some countries' roads transfer to countries it has never seen? This page addresses RQ1." />
      <div className="container section-tight">
        <AsyncBlock state={countries} label="Loading country results…">
          {(payload) => <CountryAnalysis payload={payload} />}
        </AsyncBlock>
        <div className="grid grid-2" style={{ marginTop: 24 }}>
          <AsyncBlock state={stats}>{(p) => <DatasetComposition payload={p} />}</AsyncBlock>
          <Card title="Dataset statistics ≠ national road conditions">
            <div className="notice info" style={{ marginBottom: 14 }}>
              <Icon name="info" />
              <p>Nothing on this page describes the actual condition of any country's road network.</p>
            </div>
            <p className="small">RDD2022 images were collected along selected routes with particular cameras and capture rules (smartphone, dash-cam, motorbike or drone). Counts of damage in the dataset reflect <b>where and how data was collected</b>, not how damaged a country's roads are.</p>
            <p className="small" style={{ marginBottom: 0 }}>Likewise, a lower score for a country means the <b>model</b> transfers poorly to those images. It is not a judgement about that country's infrastructure. National road-condition statistics are not used or shown anywhere on this platform.</p>
          </Card>
        </div>
      </div>
    </>
  )
}

function CountryAnalysis({ payload }) {
  const d = payload.data
  const modelIds = Object.keys(d.models)
  const [metric, setMetric] = useState('map50')
  const [model, setModel] = useState(modelIds[0])
  const [selected, setSelected] = useState(d.countries[0]?.name)

  const ordered = useMemo(() => [...d.countries].sort((a, b) => (a.role === b.role ? 0 : a.role === 'train' ? -1 : 1)), [d.countries])
  const mapItems = d.countries.map((c) => ({ iso_numeric: c.iso_numeric, name: c.name, role: c.role, value: c.metrics[model]?.[metric] ?? null }))
  const barRows = ordered.map((c) => ({ name: shortName(c.name), full: c.name, role: c.role, ...Object.fromEntries(modelIds.map((m) => [m, c.metrics[m]?.[metric] ?? null])) }))

  const groupAvg = (role, m) => mean(d.countries.filter((c) => c.role === role).map((c) => c.metrics[m]?.[metric]))
  const gapRows = modelIds.map((m) => {
    const tr = groupAvg('train', m)
    const un = groupAvg('unseen', m)
    return { model: m, name: d.models[m], train: tr, unseen: un, gap: tr !== null && un !== null ? tr - un : null, rel: tr ? (tr - un) / tr : null }
  })
  const sel = d.countries.find((c) => c.name === selected)
  const legend = modelIds.map((m) => <LegendItem key={m} color={MODEL_META[m]?.hex}>{d.models[m]}</LegendItem>)

  return (
    <div className="stack">
      <DataNotice payload={payload} what="country-wise metrics on this page" />

      <Card title="Evaluation protocol" subtitle={d.protocol.description} actions={<SourceBadge source={payload.source} />}>
        <div className="grid grid-2">
          <div><h4>Training countries</h4><div className="row">{d.protocol.train_countries.map((c) => <span key={c} className="chip chip-train">{c}</span>)}</div></div>
          <div><h4>Unseen countries (never used for training)</h4><div className="row">{d.protocol.unseen_countries.map((c) => <span key={c} className="chip chip-unseen">{c}</span>)}</div></div>
        </div>
      </Card>

      <div className="row-between">
        <Segmented label="Metric" value={metric} onChange={setMetric} options={METRIC_KEYS.map((k) => ({ value: k, label: METRICS[k].label }))} />
        <Segmented label="Model" value={model} onChange={setModel} options={modelIds.map((m) => ({ value: m, label: MODEL_META[m]?.short || d.models[m] }))} />
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>{METRICS[metric].plain}.</p>

      <div className="split split-right">
        <Card title={`${METRICS[metric].label} by country · ${d.models[model]}`} subtitle="Click a country for details." actions={<SourceBadge source={payload.source} />}>
          <WorldMap items={mapItems} selected={selected} onSelect={setSelected} format={(v) => pct(v, 1)} metricLabel={METRICS[metric].label} />
        </Card>
        <Card title={sel?.name || 'Select a country'}>
          {sel ? (
            <>
              <span className={`chip ${sel.role === 'train' ? 'chip-train' : 'chip-unseen'}`}>{sel.role === 'train' ? 'Training country' : 'Unseen country'}</span>
              <div className="table-wrap" style={{ marginTop: 14 }}>
                <table className="data">
                  <thead><tr><th>Metric</th>{modelIds.map((m) => <th key={m} className="num">{m === 'improved' ? 'Scale-aw.' : MODEL_META[m]?.short || m}</th>)}</tr></thead>
                  <tbody>
                    {METRIC_KEYS.map((k) => (
                      <tr key={k} className={k === metric ? 'selected' : ''}>
                        <td>{METRICS[k].label}</td>
                        {modelIds.map((m) => <td key={m} className="num">{pct(sel.metrics[m]?.[k], 1)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="small muted" style={{ marginTop: 12, marginBottom: 0 }}>Test images: {sel.test_images ?? 'not recorded in this dataset'}</p>
            </>
          ) : <EmptyState title="No country selected" />}
        </Card>
      </div>

      <div className="grid grid-2">
        <ChartCard title={`${METRICS[metric].label} per country`} subtitle="Training countries first, then unseen countries." source={payload.source} legend={legend}
          table={<SimpleTable columns={[{ key: 'full', label: 'Country' }, { key: 'role', label: 'Role' }, ...modelIds.map((m) => ({ key: m, label: d.models[m], num: true, render: (r) => pct(r[m], 1) }))]} rows={barRows} />}>
          <div className="chart-box">
            <ResponsiveContainer>
              <BarChart data={barRows} barGap={2} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D9E1EE" strokeDasharray="3 4" />
                <XAxis dataKey="name" {...axis} interval={0} tick={({ x, y, payload: p }) => {
                  const row = barRows.find((r) => r.name === p.value)
                  return (
                    <g transform={`translate(${x},${y + 12})`}>
                      <text textAnchor="middle" fontSize="11" fill="var(--ink-2)">{p.value}</text>
                      <text textAnchor="middle" y="14" fontSize="9.5" fill={row?.role === 'train' ? '#1B2C52' : '#8A5A1E'}>{row?.role === 'train' ? 'train' : 'unseen'}</text>
                    </g>
                  )
                }} height={42} />
                <YAxis domain={[0, 1]} tickFormatter={(v) => pct(v)} {...axis} axisLine={false} />
                <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => pct(v, 1)} labelFormat={(l, p) => `${p?.[0]?.payload.full} (${p?.[0]?.payload.role})`} />} />
                {modelIds.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} name={d.models[m]} fill={MODEL_META[m]?.hex} radius={[10, 10, 3, 3]} maxBarSize={28} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <Card title="Generalisation gap" subtitle={`Average ${METRICS[metric].label}: training vs. unseen countries (computed from the country values).`} actions={<SourceBadge source={payload.source} />}>
          <div className="stack" style={{ marginTop: 4 }}>
            {gapRows.map((g) => (
              <div key={g.model}>
                <div className="row-between" style={{ marginBottom: 8 }}>
                  <h4 style={{ margin: 0 }}><span className="swatch" style={{ background: MODEL_META[g.model]?.hex, marginRight: 8 }} />{g.name}</h4>
                  <span className="mono small">gap {g.gap !== null ? `${(g.gap * 100).toFixed(1)} pts` : '—'}{g.rel !== null ? ` (−${(g.rel * 100).toFixed(0)}% relative)` : ''}</span>
                </div>
                {[['Training countries', g.train, '#1B2C52'], ['Unseen countries', g.unseen, '#D98E3A']].map(([label, v, c]) => (
                  <div key={label} className="row" style={{ gap: 10, flexWrap: 'nowrap', marginBottom: 6 }}>
                    <span className="small" style={{ width: 130, flex: 'none' }}>{label}</span>
                    <div className="bar-track" style={{ flex: 1, height: 10 }}><div className="bar-fill" style={{ width: pct(v), background: c }} /></div>
                    <span className="mono small" style={{ width: 52, textAlign: 'right' }}>{pct(v, 1)}</span>
                  </div>
                ))}
              </div>
            ))}
            <p className="small muted" style={{ margin: 0 }}>The gap is the drop in performance when the model is applied to roads from countries outside its training data: a direct measure of cross-regional generalisation.</p>
          </div>
        </Card>
      </div>
    </div>
  )
}

function DatasetComposition({ payload }) {
  const countries = payload.data?.countries
  return (
    <Card title="Dataset composition by country" subtitle="Images and annotated instances per country in RDD2022." actions={payload.data && <SourceBadge source={payload.source} />}>
      {!countries ? (
        <EmptyState title="Not computed yet" icon="database">Real RDD2022 statistics have not been computed yet. They will appear here once the dataset has been analysed.</EmptyState>
      ) : (
        <SimpleTable
          columns={[
            { key: 'name', label: 'Country' },
            { key: 'images', label: 'Images', num: true, render: (r) => r.images.toLocaleString() },
            { key: 'instances', label: 'Instances', num: true, render: (r) => r.instances.toLocaleString() },
            { key: 'small', label: 'Small instances', num: true, render: (r) => `${r.by_size.small.toLocaleString()} (${pct(r.instances ? r.by_size.small / r.instances : null)})` },
          ]}
          rows={countries}
          rowKey={(r) => r.name}
        />
      )}
    </Card>
  )
}
