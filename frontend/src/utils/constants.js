// Visual identities shared across the platform.
// Colours are validated categorical slots (blue / orange / aqua / magenta);
// identity is always also given as a text label, never by colour alone.

export const CLASS_META = {
  D00: { label: 'Longitudinal crack', short: 'Longitudinal', color: '#338ced' },
  D10: { label: 'Transverse crack', short: 'Transverse', color: '#f47230' },
  D20: { label: 'Alligator crack', short: 'Alligator', color: '#00b894' },
  D40: { label: 'Pothole', short: 'Pothole', color: '#ee7fac' },
}
export const classMeta = (code) => CLASS_META[code] || { label: code, short: code, color: '#9aa5b1' }

export const MODEL_META = {
  baseline: { name: 'Baseline YOLO', short: 'Baseline', color: 'var(--series-baseline)', hex: '#257de0' },
  improved: { name: 'Scale-aware YOLO', short: 'Scale-aware', color: 'var(--series-improved)', hex: '#f47230' },
}

export const SIZE_META = {
  small: { label: 'Small', rule: 'area < 32² px' },
  medium: { label: 'Medium', rule: '32² – 96² px' },
  large: { label: 'Large', rule: '≥ 96² px' },
}
export const SIZES = ['small', 'medium', 'large']

// Single-hue sequential ramp (light -> dark blue) for magnitudes.
export const SEQ_RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']

export const METRICS = {
  map50: { label: 'mAP@0.5', plain: 'Overall detection quality (mean average precision at IoU 0.5)' },
  precision: { label: 'Precision', plain: 'Of the defects the model reported, the share that were real' },
  recall: { label: 'Recall', plain: 'Of the real defects, the share the model found' },
  small_recall: { label: 'Small-object recall', plain: 'Share of small defects (area < 32² px) that were found' },
  map50_95: { label: 'mAP@0.5:0.95', plain: 'Detection quality averaged over stricter box-overlap thresholds' },
  inference_ms: { label: 'Inference time', plain: 'Average time to process one image (milliseconds)' },
}

export const FAILURE_TYPES = {
  false_negative: { label: 'False negative', desc: 'Real damage the model missed' },
  false_positive: { label: 'False positive', desc: 'Model reported damage that is not there' },
  misclassification: { label: 'Misclassification', desc: 'Damage found but given the wrong category' },
  mixed: { label: 'Mixed errors', desc: 'Both missed and false detections' },
}

export const FAILURE_CAUSES = {
  small_object: 'Small object',
  shadow: 'Shadow',
  road_marking: 'Road marking',
  low_light: 'Low light',
  repair_patch: 'Repair / sealant',
  class_confusion: 'Class confusion',
  fragmented: 'Fragmented detection',
  unreviewed: 'Not yet reviewed',
}

export const NAV = [
  { to: '/', label: 'Home', end: true },
  { to: '/lab', label: 'Detection Lab' },
  { to: '/small-damage', label: 'Small Damage' },
  { to: '/countries', label: 'Cross-Country' },
  { to: '/arena', label: 'Model Arena' },
  { to: '/failures', label: 'Failure Gallery' },
  { to: '/experiments', label: 'Experiments' },
  { to: '/methodology', label: 'Methodology' },
]
