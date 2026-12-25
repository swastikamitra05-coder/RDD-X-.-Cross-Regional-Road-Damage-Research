// Thin API client. All requests go through /api (proxied to FastAPI in dev).
// With VITE_DEMO_ONLY=true the bundled demo data is used and /api is never called.
import { useCallback, useEffect, useRef, useState } from 'react'
import { DEMO_ONLY, demoApi } from './demo'
import { ApiError } from './errors'
import { createLatest } from './latest'

const UNAVAILABLE = 'The research server is not available right now. Please try again in a moment.'
  + (import.meta.env.DEV ? ' (Developer: start the backend with "uvicorn app.main:app"; see README.)' : '')

async function request(path, options = {}) {
  if (DEMO_ONLY) throw new ApiError('Live analysis is turned off in this online demo.', 0)
  let res
  try {
    res = await fetch(path, options)
  } catch (e) {
    if (e.name === 'AbortError') throw e
    throw new ApiError(UNAVAILABLE, 0)
  }
  let body = null
  const text = await res.text()
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = null
  }
  // A non-JSON reply means we reached a proxy or web host, not the research API.
  if (body === null) throw new ApiError(UNAVAILABLE, res.status)
  if (!res.ok) {
    const detail = body?.detail
    const msg = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join('; ') : 'The research server could not complete this request. Please try again.'
    throw new ApiError(msg, res.status)
  }
  return body
}

const liveApi = {
  status: () => request('/api/status'),
  dataset: (name) => request(`/api/data/${encodeURIComponent(name)}`),
  detect: (formData, signal) => request('/api/detect', { method: 'POST', body: formData, signal }),
  compare: (formData, signal) => request('/api/compare', { method: 'POST', body: formData, signal }),
}

export const api = DEMO_ONLY ? demoApi : liveApi

/** createLatest() for a component: also cancels when the page is left. */
export function useLatestRequest() {
  const [latest] = useState(createLatest)
  useEffect(() => latest.cancel, [latest])
  return latest
}

/** Generic data hook with loading / error / reload. */
export function useApi(fn, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const fnRef = useRef(fn)
  fnRef.current = fn
  const load = useCallback(() => {
    let cancelled = false
    setState((s) => ({ ...s, loading: true, error: null }))
    fnRef.current()
      .then((data) => !cancelled && setState({ data, error: null, loading: false }))
      .catch((error) => !cancelled && setState({ data: null, error, loading: false }))
    return () => {
      cancelled = true
    }
  }, deps) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => load(), [load])
  return { ...state, reload: load }
}

export const useDataset = (name) => useApi(() => api.dataset(name), [name])

/** Fetch a bundled sample image as a File so it can be posted like an upload. */
export async function sampleToFile(sample) {
  const res = await fetch(sample.image)
  if (!res.ok) throw new ApiError('The sample image could not be loaded. Please try again.', res.status)
  const blob = await res.blob()
  const name = sample.image.split('/').pop()
  return new File([blob], name, { type: blob.type || 'image/jpeg' })
}
