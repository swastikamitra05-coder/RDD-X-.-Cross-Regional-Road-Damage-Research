import { Suspense, useEffect, useRef, useState } from 'react'
import { Link, NavLink, useLocation, useOutlet } from 'react-router-dom'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { NAV } from '../utils/constants'
import ErrorBoundary from './ErrorBoundary'
import { useStatus } from './StatusContext'
import { EASE, Icon, Loading } from './ui'

function StatusPill() {
  const { data, error, loading } = useStatus()
  if (loading) return null
  if (error) return <span className="status offline" title={error.message}><b aria-hidden="true" />API offline</span>
  const model = data.mode === 'model'
  return (
    <Link to="/lab" className={`status ${model ? 'model' : ''}`} title={model ? 'A trained model is connected' : data.frontend_only ? 'Online demo: example data only, with no live analysis.' : 'No trained model is connected yet; outputs are illustrative.'}>
      <b aria-hidden="true" />{model ? 'Model connected' : 'Demo mode'}
    </Link>
  )
}

function NavLinks() {
  const [hover, setHover] = useState(null)
  return (
    <ul className="links" onMouseLeave={() => setHover(null)}>
      {NAV.map((n) => (
        <li key={n.to} onMouseEnter={() => setHover(n.to)}>
          <NavLink to={n.to} end={n.end}>
            {({ isActive }) => (
              <>
                {isActive && <motion.span layoutId="nav-active" className="nav-active" transition={{ type: 'spring', stiffness: 420, damping: 34 }} />}
                {!isActive && hover === n.to && (
                  <motion.span layoutId="nav-hover" className="nav-hover" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ type: 'spring', stiffness: 500, damping: 38 }} />
                )}
                {n.label}
              </>
            )}
          </NavLink>
        </li>
      ))}
    </ul>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)
  const { pathname, hash } = useLocation()
  const outlet = useOutlet()
  const reduce = useReducedMotion()
  const sheetRef = useRef(null)

  useEffect(() => {
    setOpen(false)
    if (!hash) window.scrollTo({ top: 0, behavior: 'instant' })
  }, [pathname]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open) return
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open])

  return (
    <>
      <a href="#main" className="skip-link">Skip to content</a>
      <header className="nav-shell">
        <nav className="nav-in" aria-label="Primary">
          <Link to="/" className="brand" aria-label="RDD-X home"><i aria-hidden="true" />RDD-X</Link>
          <NavLinks />
          <StatusPill />
          <button className="menu-btn" aria-expanded={open} aria-controls="mobile-sheet" onClick={() => setOpen((o) => !o)}>
            <Icon name={open ? 'close' : 'menu'} size={18} /><span className="sr-only">Menu</span>
          </button>
          <AnimatePresence>
            {open && (
              <motion.div
                id="mobile-sheet"
                ref={sheetRef}
                className="mobile-sheet"
                initial={{ opacity: 0, y: -8, scale: 0.98 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -6, scale: 0.98 }}
                transition={{ type: 'spring', stiffness: 420, damping: 32 }}
              >
                {NAV.map((n, i) => (
                  <motion.div key={n.to} initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.02 * i, duration: 0.3, ease: EASE }}>
                    <NavLink to={n.to} end={n.end} style={{ display: 'block' }}>{n.label}</NavLink>
                  </motion.div>
                ))}
              </motion.div>
            )}
          </AnimatePresence>
        </nav>
      </header>

      <main id="main">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={pathname}
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduce ? { opacity: 1 } : { opacity: 0, y: -6 }}
            transition={{ duration: 0.35, ease: EASE }}
          >
            <ErrorBoundary><Suspense fallback={<Loading height="60vh" />}>{outlet}</Suspense></ErrorBoundary>
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="site-footer">
        <div className="container">
          <div className="foot-top">
            <div>
              <Link to="/" className="brand" style={{ marginBottom: 12 }}><i aria-hidden="true" />RDD-X</Link>
              <p style={{ margin: 0 }}>Cross-Regional Generalisation of Small Road Damage Detection Using Deep Learning. An undergraduate Computer Vision &amp; AI research project.</p>
            </div>
            <div>
              <h4>Research tools</h4>
              <ul>{NAV.slice(1, 7).map((n) => <li key={n.to}><Link to={n.to}>{n.label}</Link></li>)}</ul>
            </div>
            <div>
              <h4>About the data</h4>
              <p>This project studies RDD2022 (Arya et al., 2022). The bundled sample images are synthetic, not RDD2022 images. Values labelled <em>Demonstration data</em> are illustrative and are not research findings.</p>
              <Link to="/methodology">Methodology &amp; references →</Link>
            </div>
          </div>
          <div className="foot">
            <span><strong style={{ color: 'var(--ink)' }}>RDD-X</strong> · Undergraduate research, {new Date().getFullYear()}</span>
            <span>React · FastAPI · OpenCV · YOLO</span>
          </div>
        </div>
      </footer>
    </>
  )
}
