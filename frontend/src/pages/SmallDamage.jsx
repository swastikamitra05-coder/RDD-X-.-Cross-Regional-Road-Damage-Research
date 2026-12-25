import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useDataset } from '../api/client'
import { AsyncBlock, Card, ChartCard, ChartTooltip, DataNotice, EmptyState, LegendItem, PageHeader, Segmented, SimpleTable, SourceBadge } from '../components/ui'
import { pct } from '../utils/boxes'
import { classMeta, MODEL_META, SEQ_RAMP, SIZE_META, SIZES } from '../utils/constants'

const axis = { stroke: 'var(--navy-tint-2)', tickLine: false, tickMargin: 8 }
const grid = <CartesianGrid vertical={false} stroke="#D9E1EE" strokeDasharray="3 4" />

function heatColor(v) {
  if (v === null || v === undefined) return { background: 'var(--paper-2)', color: 'var(--muted)' }
  const i = Math.min(SEQ_RAMP.length - 1, Math.floor(v * SEQ_RAMP.length))
  return { background: SEQ_RAMP[i], color: i >= 3 ? '#fff' : 'var(--ink)' }
}

export default function SmallDamage() {
  const sizes = useDataset('size_analysis')
  const stats = useDataset('dataset_stats')
  return (
    <>
      <PageHeader index="03" eyebrow="Research tool" title="Small Damage Intelligence"
        lead="Detection performance broken down by defect size. Small defects (early-stage cracks, distant potholes) are the focus of RQ2 and RQ3." />
      <div className="container section-tight">
        <AsyncBlock state={sizes} label="Loading size analysis…">
          {(payload) => <SizeAnalysis payload={payload} />}
        </AsyncBlock>
        <div style={{ marginTop: 24 }}>
          <AsyncBlock state={stats} label="Loading dataset statistics…">
            {(payload) => <DatasetSizes payload={payload} />}
          </AsyncBlock>
        </div>
      </div>
    </>
  )
}

function SizeAnalysis({ payload }) {
  const d = payload.data
  const modelIds = Object.keys(d.models)
  const [model, setModel] = useState(modelIds[modelIds.length - 1])
  const [heatModel, setHeatModel] = useState(modelIds[0])

  const recallRows = SIZES.map((s) => ({
    size: SIZE_META[s].label,
    ...Object.fromEntries(modelIds.map((m) => [m, d.models[m].by_size[s].recall])),
  }))
  const missRows = SIZES.map((s) => ({ size: SIZE_META[s].label, ...d.models[model].by_size[s] }))
  const countryRows = Object.keys(d.country_small_recall[modelIds[0]] || {}).map((c) => ({
    country: c,
    ...Object.fromEntries(modelIds.map((m) => [m, d.country_small_recall[m]?.[c] ?? null])),
  }))

  // Derived observations (computed from the data shown, not hard-coded).
  const b = d.models[modelIds[0]].by_size
  const missShare = b.small.gt ? b.small.missed / b.small.gt : null
  const improvedId = modelIds.find((m) => m !== modelIds[0])
  const gain = improvedId ? (d.models[improvedId].by_size.small.recall ?? 0) - (b.small.recall ?? 0) : null

  const modelOpts = modelIds.map((m) => ({ value: m, label: MODEL_META[m]?.short || d.models[m].name }))
  const legend = modelIds.map((m) => <LegendItem key={m} color={MODEL_META[m]?.hex}>{d.models[m].name}</LegendItem>)

  return (
    <div className="stack">
      <DataNotice payload={payload} what="size-stratified statistics on this page" />

      <div className="grid grid-4">
        <div className="card stat"><div className="label">Size thresholds</div><div className="value" style={{ fontSize: '1.15rem', marginTop: 8 }}>{d.thresholds.small}</div><div className="sub">= small ({d.thresholds.mode} pixels, COCO convention)</div></div>
        <div className="card stat"><div className="label">Small defects missed · {d.models[modelIds[0]].name}</div><div className="value">{pct(missShare)}</div><div className="sub">{b.small.missed} of {b.small.gt} small instances</div><div style={{ marginTop: 12 }}><SourceBadge source={payload.source} /></div></div>
        <div className="card stat"><div className="label">Recall gap, small vs. large</div><div className="value">{b.large.recall !== null && b.small.recall !== null ? `${((b.large.recall - b.small.recall) * 100).toFixed(0)} pts` : '—'}</div><div className="sub">{d.models[modelIds[0]].name}</div><div style={{ marginTop: 12 }}><SourceBadge source={payload.source} /></div></div>
        <div className="card stat"><div className="label">Small-recall change, scale-aware</div><div className="value">{gain !== null ? `${gain >= 0 ? '+' : ''}${(gain * 100).toFixed(0)} pts` : '—'}</div><div className="sub">vs. baseline</div><div style={{ marginTop: 12 }}><SourceBadge source={payload.source} /></div></div>
      </div>

      <div className="grid grid-2">
        <ChartCard title="Recall by defect size" subtitle="Share of ground-truth defects detected, per size bucket." source={payload.source} legend={legend}
          table={<SimpleTable columns={[{ key: 'size', label: 'Size' }, ...modelIds.map((m) => ({ key: m, label: d.models[m].name, num: true, render: (r) => pct(r[m], 1) }))]} rows={recallRows} />}>
          <div className="chart-box">
            <ResponsiveContainer>
              <BarChart data={recallRows} barGap={2} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                {grid}
                <XAxis dataKey="size" {...axis} />
                <YAxis domain={[0, 1]} tickFormatter={(v) => pct(v)} {...axis} axisLine={false} />
                <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => pct(v, 1)} />} />
                {modelIds.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} name={d.models[m].name} fill={MODEL_META[m]?.hex} radius={[10, 10, 3, 3]} maxBarSize={44} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard title="Detected vs. missed" subtitle="Absolute counts of ground-truth defects by size." source={payload.source}
          actions={<Segmented options={modelOpts} value={model} onChange={setModel} label="Model" />}
          legend={<><LegendItem color="#2370cd">Detected</LegendItem><LegendItem color="#e07b5f">Missed</LegendItem></>}
          table={<SimpleTable columns={[{ key: 'size', label: 'Size' }, { key: 'gt', label: 'Ground truth', num: true }, { key: 'detected', label: 'Detected', num: true }, { key: 'missed', label: 'Missed', num: true }]} rows={missRows} />}>
          <div className="chart-box">
            <ResponsiveContainer>
              <BarChart data={missRows} layout="vertical" margin={{ top: 8, right: 16, left: 4, bottom: 0 }}>
                <CartesianGrid horizontal={false} stroke="#D9E1EE" strokeDasharray="3 4" />
                <XAxis type="number" {...axis} />
                <YAxis type="category" dataKey="size" width={64} {...axis} />
                <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip />} />
                <Bar isAnimationActive={false} dataKey="detected" name="Detected" stackId="a" fill="#2370cd" stroke="#fff" strokeWidth={2} />
                <Bar isAnimationActive={false} dataKey="missed" name="Missed" stackId="a" fill="#e07b5f" stroke="#fff" strokeWidth={2} radius={[0, 8, 8, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      <div className="grid grid-2">
        <Card title="Recall by class and size" subtitle="Which damage types are missed when small? Darker = higher recall."
          actions={<><Segmented options={modelOpts} value={heatModel} onChange={setHeatModel} label="Model" /><SourceBadge source={payload.source} /></>}>
          <div className="table-wrap" style={{ border: 0 }}>
            <table className="data">
              <thead><tr><th>Class</th>{SIZES.map((s) => <th key={s} style={{ textAlign: 'center' }}>{SIZE_META[s].label}</th>)}</tr></thead>
              <tbody>
                {Object.entries(d.class_size_recall[heatModel] || {}).map(([code, row]) => (
                  <tr key={code}>
                    <td><span className="row" style={{ gap: 8 }}><span className="swatch" style={{ background: classMeta(code).color }} />{classMeta(code).label}</span></td>
                    {SIZES.map((s) => <td key={s}><div className="heat" style={heatColor(row[s])}>{pct(row[s])}</div></td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <ChartCard title="Small-object recall by country" subtitle="Does the small-object gap widen on unseen roads?" source={payload.source} legend={legend}
          table={<SimpleTable columns={[{ key: 'country', label: 'Country' }, ...modelIds.map((m) => ({ key: m, label: d.models[m].name, num: true, render: (r) => pct(r[m], 1) }))]} rows={countryRows} />}>
          {countryRows.length === 0 ? <EmptyState title="No per-country breakdown">Results for each country are not available yet.</EmptyState> : (
            <div className="chart-box">
              <ResponsiveContainer>
                <BarChart data={countryRows} barGap={2} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                  {grid}
                  <XAxis dataKey="country" {...axis} interval={0} tick={{ fontSize: 11 }} tickFormatter={(c) => (c === 'Czech Republic' ? 'Czechia' : c === 'United States' ? 'USA' : c)} />
                  <YAxis domain={[0, 'auto']} tickFormatter={(v) => pct(v)} {...axis} axisLine={false} />
                  <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => pct(v, 1)} />} />
                  {modelIds.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} name={d.models[m].name} fill={MODEL_META[m]?.hex} radius={[10, 10, 3, 3]} maxBarSize={28} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </ChartCard>
      </div>

      <Card title="Why small defects are hard">
        <div className="grid grid-3">
          <div><h4>Resolution loss</h4><p className="small muted">A 1920 px dash-cam frame resized to 640 px shrinks every crack three-fold; a 30 px crack becomes 10 px.</p></div>
          <div><h4>Feature stride</h4><p className="small muted">The coarsest YOLO feature maps sample the image every 32 px, so objects smaller than one cell have weak, easily lost signal.</p></div>
          <div><h4>Scale-aware remedies</h4><p className="small muted">Tiled inference keeps native resolution; contrast enhancement raises crack-to-asphalt contrast. Both are tested in the Experiments section.</p></div>
        </div>
      </Card>
    </div>
  )
}

function DatasetSizes({ payload }) {
  const countries = payload.data?.countries
  return (
    <ChartCard title="Object-size distribution in RDD2022" subtitle="How many annotated defects fall in each size bucket, per country (dataset statistic, not model performance)."
      source={payload.data ? payload.source : undefined}
      legend={countries && SIZES.map((s, i) => <LegendItem key={s} color={[SEQ_RAMP[2], SEQ_RAMP[4], SEQ_RAMP[6]][i]}>{SIZE_META[s].label} ({SIZE_META[s].rule})</LegendItem>)}>
      {!countries ? (
        <EmptyState title="Not computed yet" icon="database">
          Real RDD2022 statistics have not been computed yet. They will appear here once the dataset has been analysed.
        </EmptyState>
      ) : (
        <div className="chart-box tall">
          <ResponsiveContainer>
            <BarChart data={countries.map((c) => ({ name: c.name, ...c.by_size }))} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
              {grid}
              <XAxis dataKey="name" {...axis} interval={0} tick={{ fontSize: 11 }} />
              <YAxis {...axis} axisLine={false} />
              <Tooltip cursor={{ fill: 'rgba(12,31,54,.04)' }} content={<ChartTooltip format={(v) => v.toLocaleString()} />} />
              {SIZES.map((s, i) => <Bar isAnimationActive={false} key={s} dataKey={s} name={SIZE_META[s].label} stackId="s" fill={[SEQ_RAMP[2], SEQ_RAMP[4], SEQ_RAMP[6]][i]} stroke="#fff" strokeWidth={2} />)}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </ChartCard>
  )
}
