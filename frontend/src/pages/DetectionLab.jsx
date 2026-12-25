import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, sampleToFile, useDataset, useLatestRequest } from '../api/client'
import { DEMO_ONLY } from '../api/demo'
import AnnotatedImage, { BoxLegend } from '../components/AnnotatedImage'
import { useStatus } from '../components/StatusContext'
import { Card, EmptyState, ErrorState, Icon, Loading, PageHeader, SourceBadge } from '../components/ui'
import { pct, ms } from '../utils/boxes'
import { classMeta, SIZE_META, SIZES } from '../utils/constants'

const ACCEPT = ['image/jpeg', 'image/png', 'image/webp']

function validateFile(file, maxMb, exts) {
  const ext = '.' + (file.name.split('.').pop() || '').toLowerCase()
  if (!exts.includes(ext) || (file.type && !ACCEPT.includes(file.type))) return `Unsupported file type. Please choose a JPG, PNG or WebP image.`
  if (file.size > maxMb * 1024 * 1024) return `This file is ${(file.size / 1048576).toFixed(1)} MB; the limit is ${maxMb} MB.`
  if (file.size === 0) return 'The selected file is empty.'
  return null
}

export default function DetectionLab() {
  const status = useStatus()
  const samples = useDataset('samples')
  const [input, setInput] = useState(null) // { file, url, sampleId, name }
  const [inputError, setInputError] = useState(null)
  const [modelId, setModelId] = useState('improved')
  const [conf, setConf] = useState(0.25)
  const [steps, setSteps] = useState(['clahe'])
  const [sliced, setSliced] = useState(true)
  const [showGt, setShowGt] = useState(true)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState(null)
  const [runError, setRunError] = useState(null)
  const [drag, setDrag] = useState(false)
  const fileRef = useRef(null)
  const { begin } = useLatestRequest()

  const st = status.data
  const maxMb = st?.upload?.max_mb ?? 10
  const exts = st?.upload?.extensions ?? ['.jpg', '.jpeg', '.png', '.webp']
  const model = st?.models?.find((m) => m.id === modelId)
  const modelMode = !!model?.ready
  const runLabel = modelMode ? 'Run detection' : DEMO_ONLY ? 'Show example boxes' : 'Run analysis'

  // Reset processing options to the chosen model's defaults.
  useEffect(() => {
    if (!model) return
    setSteps(model.default_preprocessing)
    setSliced(model.default_sliced)
  }, [modelId, model?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => input?.url?.startsWith('blob:') && URL.revokeObjectURL(input.url), [input])

  const pickFile = (file) => {
    if (!file || DEMO_ONLY) return
    const err = validateFile(file, maxMb, exts)
    if (err) {
      setInputError(err)
      return
    }
    begin() // cancel any analysis of the previous image
    setRunning(false)
    setInputError(null)
    setResult(null)
    setRunError(null)
    setInput({ file, url: URL.createObjectURL(file), sampleId: null, name: file.name })
  }

  const pickSample = async (s) => {
    const signal = begin()
    setRunning(false)
    setInputError(null)
    setResult(null)
    setRunError(null)
    try {
      const file = await sampleToFile(s)
      if (signal.aborted) return
      setInput({ file, url: s.image, sampleId: s.id, name: s.title })
    } catch (e) {
      if (!signal.aborted) setInputError(e.message)
    }
  }

  const run = async () => {
    if (!input) return
    const signal = begin()
    const fd = new FormData()
    fd.append('file', input.file)
    fd.append('model_id', modelId)
    fd.append('confidence', String(conf))
    fd.append('preprocessing', steps.join(','))
    fd.append('sliced', String(sliced))
    if (input.sampleId) fd.append('sample_id', input.sampleId)
    setRunning(true)
    setRunError(null)
    try {
      const r = await api.detect(fd, signal)
      if (!signal.aborted) setResult(r)
    } catch (e) {
      if (!signal.aborted) setRunError(e)
    } finally {
      if (!signal.aborted) setRunning(false)
    }
  }

  const toggleStep = (id) => setSteps((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))

  return (
    <>
      <PageHeader index="01" eyebrow="Research tool" title="AI Detection Lab"
        lead="Run a road image through the research pipeline: OpenCV preprocessing, optional tiled inference for small defects, and YOLO detection." />
      <div className="container section-tight">
        {status.error && <ErrorState error={status.error} onRetry={status.reload} title="Research API unavailable" />}
        {st && !modelMode && (
          <div className="notice demo" role="note" style={{ marginBottom: 20 }}>
            <Icon name="flask" />
            <div>
              <strong>{DEMO_ONLY ? 'Online demo: example boxes only' : 'Demonstration mode: no trained model connected'}</strong>
              {DEMO_ONLY ? <p>Pick a synthetic sample to see hand-written example boxes. No image processing or model runs here, so nothing on this page is a real detection.</p> : <p>
                {model?.reason} Uploaded images still go through <em>real</em> OpenCV preprocessing and quality analysis, but no damage
                predictions are produced. Sample images show pre-authored, clearly labelled illustrative boxes.
              </p>}
            </div>
          </div>
        )}

        <div className="split">
          {/* -------- controls -------- */}
          <div className="stack">
            <Card title="1 · Choose an image">
              {DEMO_ONLY ? (
                <div className="notice info" role="note">
                  <Icon name="upload" />
                  <div><strong>Uploads are off in this online demo</strong><p>Analysing your own photo needs the project's Python server, which is not part of this site.</p></div>
                </div>
              ) : <div
                className={`dropzone ${drag ? 'drag' : ''}`}
                role="button"
                tabIndex={0}
                onClick={() => fileRef.current?.click()}
                onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), fileRef.current?.click())}
                onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); pickFile(e.dataTransfer.files?.[0]) }}
              >
                <Icon name="upload" size={24} />
                <strong>Drop a road image or click to browse</strong>
                <span className="small muted">JPG, PNG or WebP · up to {maxMb} MB</span>
                <input ref={fileRef} type="file" accept={exts.join(',')} hidden onChange={(e) => { pickFile(e.target.files?.[0]); e.target.value = '' }} />
              </div>}
              {inputError && <p className="small" role="alert" style={{ color: 'var(--danger)', marginTop: 10, marginBottom: 0 }}>{inputError}</p>}

              <div className="row-between" style={{ marginTop: 18, marginBottom: 8 }}>
                <span className="small" style={{ fontWeight: 600 }}>{DEMO_ONLY ? 'Choose a sample' : 'Or try a sample'}</span>
                {samples.data && <SourceBadge source={samples.data.source} label={samples.data.source === 'demo' ? 'Synthetic samples' : undefined} />}
              </div>
              {samples.loading && <div className="skeleton" style={{ height: 52 }} />}
              {samples.error && <p className="small muted">Samples unavailable: {samples.error.message}</p>}
              {samples.data?.data?.length > 0 && (
                <div className="thumbs">
                  {samples.data.data.map((s) => (
                    <button key={s.id} type="button" className="thumb" aria-pressed={input?.sampleId === s.id} onClick={() => pickSample(s)} title={s.title}>
                      <img src={s.image} alt={s.title} loading="lazy" />
                    </button>
                  ))}
                </div>
              )}
            </Card>

            <Card title="2 · Configure">
              <label className="field">
                <span className="field-label">Model</span>
                <select className="select" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={!st}>
                  {(st?.models ?? []).map((m) => (
                    <option key={m.id} value={m.id}>{m.name}{m.ready ? '' : ' (not connected)'}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span className="field-label"><span>Confidence threshold</span><span className="mono">{conf.toFixed(2)}</span></span>
                <input type="range" min="0.05" max="0.95" step="0.05" value={conf} onChange={(e) => setConf(Number(e.target.value))} />
              </label>
              <div className="field">
                <span className="field-label">Image processing (OpenCV)</span>
                {DEMO_ONLY && <p className="small muted" style={{ margin: 0 }}>Runs on the Python server, so it is not available in this online demo.</p>}
                {(st?.preprocessing_steps ?? []).map((p) => (
                  <label key={p.id} className="check">
                    <input type="checkbox" checked={steps.includes(p.id)} onChange={() => toggleStep(p.id)} />
                    <span><span className="t">{p.label}</span><br /><span className="d">{p.description}</span></span>
                  </label>
                ))}
              </div>
              <label className={`check ${modelMode ? '' : 'disabled'}`} title={modelMode ? '' : 'Tiled inference runs the detector, so it needs a connected model.'}>
                <input type="checkbox" checked={sliced && modelMode} disabled={!modelMode} onChange={(e) => setSliced(e.target.checked)} />
                <span>
                  <span className="t">Tiled (sliced) inference</span><br />
                  <span className="d">{modelMode ? 'Run the detector on overlapping 640 px tiles to keep small cracks large enough to detect.' : 'Available once a trained model is connected.'}</span>
                </span>
              </label>
              <hr className="divider" />
              <button type="button" className="btn btn-primary btn-block" onClick={run} disabled={!input || running || !st}>
                {running ? (DEMO_ONLY ? 'Loading…' : 'Analysing…') : runLabel}
              </button>
              {!input && <p className="small muted" style={{ textAlign: 'center', marginTop: 8, marginBottom: 0 }}>Choose an image first.</p>}
            </Card>
          </div>

          {/* -------- results -------- */}
          <div className="stack">
            {!input && !running && (
              <Card><EmptyState title="No image selected" icon="scan">{DEMO_ONLY ? 'Pick a sample to begin. Its example boxes will appear here.' : 'Upload a road photo or pick a sample to begin. Results, image analysis and model details will appear here.'}</EmptyState></Card>
            )}
            {input && !result && !running && !runError && (
              <Card title="Selected image" subtitle={input.name}>
                <AnnotatedImage src={input.url} alt="Selected road image" />
                <p className="small muted" style={{ marginTop: 12, marginBottom: 0 }}>Configure the options and press <b>{runLabel}</b>.</p>
              </Card>
            )}
            {running && <Card><Loading label={DEMO_ONLY ? 'Loading example boxes…' : modelMode ? 'Running preprocessing and detection…' : 'Running preprocessing and image analysis…'} height={320} /></Card>}
            {runError && !running && <ErrorState error={runError} onRetry={run} title="Analysis failed" />}
            {result && !running && <Results result={result} input={input} showGt={showGt} setShowGt={setShowGt} />}
          </div>
        </div>
      </div>
    </>
  )
}

function Results({ result, input, showGt, setShowGt }) {
  const { image, detections, summary } = result
  const gt = result.ground_truth
  const live = !result.frontend_only // false: no processing, timing or measurements exist to show
  const layers = useMemo(() => {
    const l = []
    if (gt && showGt) l.push({ kind: 'gt', boxes: gt })
    l.push({ kind: 'pred', boxes: detections })
    return l
  }, [gt, showGt, detections])

  return (
    <div className="stack fade-in">
      {result.mode === 'model' ? (
        <div className="notice ok"><Icon name="check" /><div><strong>Real model output</strong><p>Predictions from {result.model.name} ({result.model.weights_file}).</p></div></div>
      ) : (
        <div className="notice demo"><Icon name="flask" /><div><strong>{result.illustrative ? 'Illustrative annotations, not model output' : 'No predictions: model not connected'}</strong><p>{result.message}</p></div></div>
      )}

      <Card
        title={live ? 'Original vs. processed' : 'Original vs. annotated'}
        subtitle={`${image.width}×${image.height}px${live ? ` · ${(image.bytes / 1024).toFixed(0)} KB` : ' · synthetic image'}`}
        actions={gt && (
          <label className="row small" style={{ gap: 6, cursor: 'pointer' }}>
            <input type="checkbox" checked={showGt} onChange={(e) => setShowGt(e.target.checked)} /> Show ground truth
          </label>
        )}
      >
        <div className="grid grid-2" style={{ gap: 14 }}>
          <div>
            <AnnotatedImage src={input.url} width={image.width} height={image.height} alt="Original image" />
            <div className="annot-caption"><span>Original</span></div>
          </div>
          <div>
            <AnnotatedImage src={live ? result.preprocessing.preview : input.url} width={image.width} height={image.height} layers={layers} alt={live ? 'Processed image with detections' : 'Synthetic image with hand-written example boxes'} />
            <div className="annot-caption">
              <span>{!live ? 'Annotated (no processing applied)' : `Processed${result.preprocessing.steps.length ? `: ${result.preprocessing.steps.map((s) => s.label).join(' → ')}` : ' (no preprocessing)'}`}</span>
              {result.illustrative && <SourceBadge source="demo" label="Illustrative" />}
            </div>
          </div>
        </div>
        <div style={{ marginTop: 12 }}><BoxLegend kinds={gt && showGt ? ['pred', 'gt'] : ['pred']} /></div>
      </Card>

      <div className="grid grid-4">
        <div className="card stat"><div className="label">{live ? 'Detections' : 'Example boxes'}</div><div className="value">{summary.total}</div><div className="sub">at confidence ≥ {result.confidence_threshold}</div></div>
        <div className="card stat"><div className="label">Mean confidence</div><div className="value">{summary.mean_confidence !== null ? pct(summary.mean_confidence) : '—'}</div><div className="sub">{live ? 'across detections' : 'hand-written values'}</div></div>
        <div className="card stat"><div className="label">{live ? 'Small defects found' : 'Small example boxes'}</div><div className="value">{summary.by_size.small}</div><div className="sub">area &lt; 32² px</div></div>
        <div className="card stat"><div className="label">Inference time</div><div className="value" style={{ fontSize: '1.5rem' }}>{live ? ms(result.timing.inference_ms) : 'Not measured'}</div><div className="sub">{live ? `total ${ms(result.timing.total_ms)}` : 'no model was run'}</div></div>
      </div>

      <Card title={live ? 'Detections' : 'Example boxes'} subtitle={live ? 'Every predicted box with its category, confidence and size bucket.' : 'Hand-written for this synthetic image; not model output.'}>
        {detections.length === 0 ? (
          <EmptyState title={result.mode === 'model' ? 'No damage detected' : live ? 'No predictions available' : 'No example boxes at this threshold'}>
            {result.mode === 'model' ? 'Try lowering the confidence threshold or enabling tiled inference.' : live ? 'Connect trained weights to produce predictions (see docs/INTEGRATION.md).' : 'Try lowering the confidence threshold.'}
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table className="data">
              <thead><tr><th>Category</th><th>Code</th><th>Confidence</th><th>Size</th><th className="num">Box (x1, y1, x2, y2)</th></tr></thead>
              <tbody>
                {detections.map((d) => (
                  <tr key={d.id}>
                    <td><span className="row" style={{ gap: 8 }}><span className="swatch" style={{ background: classMeta(d.code).color }} />{d.label}</span></td>
                    <td className="mono">{d.code}</td>
                    <td style={{ minWidth: 140 }}>
                      <div className="row" style={{ gap: 8, flexWrap: 'nowrap' }}>
                        <div className="bar-track" style={{ flex: 1 }}><div className="bar-fill" style={{ width: pct(d.confidence), background: 'var(--navy-700)' }} /></div>
                        <span className="mono small">{pct(d.confidence)}</span>
                      </div>
                    </td>
                    <td>{SIZE_META[d.size_bucket].label}</td>
                    <td className="num">{d.box.map((v) => Math.round(v)).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {detections.length > 0 && (
          <div className="row" style={{ marginTop: 14 }}>
            {Object.entries(summary.by_class).map(([code, n]) => <span key={code} className="chip"><span className="swatch" style={{ background: classMeta(code).color }} />{classMeta(code).short}: {n}</span>)}
            {SIZES.map((s) => <span key={s} className="chip">{SIZE_META[s].label}: {summary.by_size[s]}</span>)}
          </div>
        )}
      </Card>

      {!live && (
        <Card title="Image analysis"><EmptyState title="Not available in the online demo" icon="scan">Image quality, processing and timing are measured by the Python server, so no values are shown here.</EmptyState></Card>
      )}
      {live && <div className="grid grid-2">
        <Card title="Image quality analysis" subtitle="Computed with OpenCV on the original image (real values).">
          <dl className="kv">
            <dt>Brightness (mean grey, 0–255)</dt><dd>{result.image_analysis.brightness}</dd>
            <dt>Contrast (std. dev.)</dt><dd>{result.image_analysis.contrast}</dd>
            <dt>Sharpness (Laplacian variance)</dt><dd>{result.image_analysis.sharpness}</dd>
          </dl>
          {result.image_analysis.flags.length > 0 ? (
            <ul className="small" style={{ margin: '14px 0 0', paddingLeft: 18, color: 'var(--accent-ink)' }}>
              {result.image_analysis.flags.map((f) => <li key={f}>{f}</li>)}
            </ul>
          ) : <p className="small muted" style={{ margin: '14px 0 0' }}>No quality issues flagged.</p>}
        </Card>
        <Card title="Model & processing" subtitle={result.model.description}>
          <dl className="kv">
            <dt>Model</dt><dd>{result.model.name}</dd>
            <dt>Status</dt><dd>{result.model.ready ? 'Connected' : 'Not connected'}</dd>
            <dt>Weights file</dt><dd className="mono">{result.model.weights_file}</dd>
            <dt>Input size</dt><dd>{result.model.imgsz}px</dd>
            <dt>Tiled inference</dt><dd>{result.preprocessing.sliced ? `Yes (${result.preprocessing.tiles} tiles)` : 'No'}</dd>
            <dt>Preprocessing time</dt><dd>{ms(result.timing.preprocess_ms)}</dd>
          </dl>
          {result.preprocessing.steps.length > 0 && (
            <ol className="small" style={{ margin: '14px 0 0', paddingLeft: 18 }}>
              {result.preprocessing.steps.map((s) => <li key={s.name}>{s.label} <span className="muted">({s.ms} ms)</span></li>)}
            </ol>
          )}
          {!result.model.ready && <p className="small muted" style={{ margin: '12px 0 0' }}>See <Link to="/methodology#integration">integration notes</Link> to connect weights.</p>}
        </Card>
      </div>}
    </div>
  )
}
