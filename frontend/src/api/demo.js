// Frontend-only demo mode (VITE_DEMO_ONLY=true): the site runs without FastAPI.
// Everything here comes from files bundled in public/demo/ (copied from the
// backend by scripts/sync-demo.mjs). Nothing is predicted, measured or timed:
// values that would need the backend are returned as null.
import { ApiError } from './errors'
import { isTrue } from './setting'

export const DEMO_ONLY = isTrue(import.meta.env.VITE_DEMO_ONLY)

const DATASETS = ['countries', 'size_analysis', 'experiments', 'failures', 'samples', 'dataset_stats']
const REASON = 'This online demo does not include a trained model.'
const MODELS = [
  { id: 'baseline', name: 'Baseline YOLO', description: 'Standard full-image inference.' },
  { id: 'improved', name: 'Scale-aware YOLO', description: 'Scale-aware pipeline: contrast enhancement + tiled (sliced) inference.' },
].map((m) => ({ ...m, ready: false, default_preprocessing: [], default_sliced: false, reason: REASON }))

/** Bundled samples live at /demo/samples/; the backend serves them at /static/samples/. */
export const sampleUrl = (path) => (DEMO_ONLY ? path.replace(/^\/static\/samples\//, '/demo/samples/') : path)

async function dataset(name) {
  if (!DATASETS.includes(name)) throw new ApiError('This demo data does not exist.', 404)
  let payload
  try {
    const res = await fetch(`/demo/data/${name}.json`)
    if (!res.ok) throw new Error(String(res.status))
    payload = await res.json()
  } catch {
    throw new ApiError('The demo data could not be loaded. Check your connection and try again.', 0)
  }
  // Only labelled demonstration files may be shown in this mode.
  if (payload.meta?.source !== 'demo') throw new ApiError('This file is not labelled as demonstration data.', 0)
  const data = Array.isArray(payload.data)
    ? payload.data.map((d) => (d.image ? { ...d, image: sampleUrl(d.image) } : d))
    : payload.data
  return { dataset: name, source: 'demo', source_label: 'Demonstration data', meta: payload.meta, data }
}

async function sampleFrom(formData) {
  const id = formData.get('sample_id')
  const sample = id && (await dataset('samples')).data.find((s) => s.id === id)
  if (!sample) throw new ApiError('Uploaded photos cannot be analysed in this online demo. Please choose a sample image.', 0)
  return sample
}

const labelled = (boxes, labels) => boxes.map((b) => ({ ...b, label: labels[b.code] || b.code }))
const LABELS = { D00: 'Longitudinal crack', D10: 'Transverse crack', D20: 'Alligator crack', D40: 'Pothole' }

/** Counts the pre-made boxes that are on screen; not a model metric. */
function summarise(boxes) {
  const by_class = {}
  const by_size = { small: 0, medium: 0, large: 0 }
  for (const b of boxes) {
    by_class[b.code] = (by_class[b.code] || 0) + 1
    by_size[b.size_bucket] += 1
  }
  return {
    total: boxes.length,
    by_class,
    by_size,
    mean_confidence: boxes.length ? boxes.reduce((n, b) => n + b.confidence, 0) / boxes.length : null,
  }
}

const authoredBoxes = (sample, modelId, confidence) =>
  labelled(sample[`pred_${modelId}`] || [], LABELS).filter((b) => b.confidence >= confidence)

const base = (sample, confidence) => ({
  mode: 'demo',
  illustrative: true,
  frontend_only: true,
  confidence_threshold: confidence,
  image: { filename: sample.image.split('/').pop(), width: sample.width, height: sample.height },
  ground_truth: labelled(sample.ground_truth, LABELS),
  message: 'These boxes were written by hand for a synthetic image. No model was run.',
})

export const demoApi = {
  status: async () => ({
    mode: 'demo',
    frontend_only: true,
    models: MODELS,
    preprocessing_steps: [],
  }),
  dataset,
  detect: async (formData) => {
    const sample = await sampleFrom(formData)
    const confidence = Number(formData.get('confidence'))
    const model = MODELS.find((m) => m.id === formData.get('model_id')) || MODELS[1]
    const detections = authoredBoxes(sample, model.id, confidence)
    return { ...base(sample, confidence), model, detections, summary: summarise(detections), preprocessing: null, image_analysis: null, timing: null }
  },
  compare: async (formData) => {
    const sample = await sampleFrom(formData)
    const confidence = Number(formData.get('confidence'))
    const runs = Object.fromEntries(MODELS.map((m) => {
      const detections = authoredBoxes(sample, m.id, confidence)
      return [m.id, { detections, summary: summarise(detections), timing: null }]
    }))
    return { ...base(sample, confidence), runs }
  },
}
