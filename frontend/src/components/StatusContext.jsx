// System status (model connected? data sources?) fetched once and shared.
import { createContext, useContext } from 'react'
import { api, useApi } from '../api/client'

const Ctx = createContext({ data: null, error: null, loading: true, reload: () => {} })

export function StatusProvider({ children }) {
  const state = useApi(() => api.status(), [])
  return <Ctx.Provider value={state}>{children}</Ctx.Provider>
}

export const useStatus = () => useContext(Ctx)
