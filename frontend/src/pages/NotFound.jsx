import { Link } from 'react-router-dom'

export default function NotFound() {
  return (
    <div className="container section" style={{ textAlign: 'center', minHeight: '50vh' }}>
      <span className="eyebrow">404</span>
      <h1>This road isn't on our map</h1>
      <p className="lead" style={{ margin: '0 auto 24px' }}>The page you're looking for doesn't exist.</p>
      <Link to="/" className="btn btn-dark">Back to home</Link>
    </div>
  )
}
