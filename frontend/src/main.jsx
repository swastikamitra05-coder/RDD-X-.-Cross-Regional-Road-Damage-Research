import { StrictMode, lazy } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { MotionConfig } from 'motion/react'
import ErrorBoundary from './components/ErrorBoundary'
import Layout from './components/Layout'
import { StatusProvider } from './components/StatusContext'
import Home from './pages/Home'
import './styles/global.css'

// Route-level code splitting keeps the first load small.
const DetectionLab = lazy(() => import('./pages/DetectionLab'))
const SmallDamage = lazy(() => import('./pages/SmallDamage'))
const CrossCountry = lazy(() => import('./pages/CrossCountry'))
const BattleArena = lazy(() => import('./pages/BattleArena'))
const FailureGallery = lazy(() => import('./pages/FailureGallery'))
const Experiments = lazy(() => import('./pages/Experiments'))
const Methodology = lazy(() => import('./pages/Methodology'))
const NotFound = lazy(() => import('./pages/NotFound'))

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <ErrorBoundary>
    <BrowserRouter>
      <StatusProvider>
        <MotionConfig reducedMotion="user">
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<Home />} />
              <Route path="lab" element={<DetectionLab />} />
              <Route path="small-damage" element={<SmallDamage />} />
              <Route path="countries" element={<CrossCountry />} />
              <Route path="arena" element={<BattleArena />} />
              <Route path="failures" element={<FailureGallery />} />
              <Route path="experiments" element={<Experiments />} />
              <Route path="methodology" element={<Methodology />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </MotionConfig>
      </StatusProvider>
    </BrowserRouter>
    </ErrorBoundary>
  </StrictMode>,
)
