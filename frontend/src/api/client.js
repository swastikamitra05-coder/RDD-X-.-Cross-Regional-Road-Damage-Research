// Thin API client. All requests go through /api (proxied to FastAPI in dev).
import { useCallback, useEffect, useRef, useState } from 'react'

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
  }
}

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(path, options)
  } catch {
    throw new ApiError(
      'Cannot reach the research API. Make sure the backend is running (see README: "uvicorn app.main:app").',
      0,
    )
  }
  let body = null
  const text = await res.text()
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = null
  }
  if (!res.ok) {
    const detail = body?.detail
    const msg = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join('; ') : `Request failed (${res.status})`
    throw new ApiError(msg, res.status)
  }
  if (body === null) throw new ApiError('The API returned an unexpected response.', res.status)
  return body
}

export const api = {
  status: () => request('/api/status'),
  dataset: (name) => request(`/api/data/${encodeURIComponent(name)}`),
  detect: (formData, signal) => request('/api/detect', { method: 'POST', body: formData, signal }),
  compare: (formData, signal) => request('/api/compare', { method: 'POST', body: formData, signal }),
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
  if (!res.ok) throw new ApiError('Could not load the sample image from the API.', res.status)
  const blob = await res.blob()
  const name = sample.image.split('/').pop()
  return new File([blob], name, { type: blob.type || 'image/jpeg' })
}
