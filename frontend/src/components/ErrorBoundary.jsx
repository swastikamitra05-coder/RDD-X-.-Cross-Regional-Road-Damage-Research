// Shows a friendly fallback if a page crashes or fails to download, instead of a blank screen.
import { Component } from 'react'

export default class ErrorBoundary extends Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error, info) {
    console.error('Page failed to render:', error, info?.componentStack)
  }

  render() {
    if (!this.state.failed) return this.props.children
    // Plain links: this must keep working even if the router is what failed.
    return (
      <div className="container section">
        <div className="notice error" role="alert">
          <div>
            <strong>This page could not be displayed</strong>
            <p>Something unexpected went wrong. Reloading the page usually fixes it.</p>
            <div className="row" style={{ marginTop: 10 }}>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => window.location.reload()}>Reload page</button>
              <a className="btn btn-ghost btn-sm" href="/">Go to Home</a>
            </div>
          </div>
        </div>
      </div>
    )
  }
}
