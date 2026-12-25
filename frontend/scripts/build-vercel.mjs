// Build command used by Vercel (see vercel.json). It is the normal production
// build, except that demo mode is on unless VITE_DEMO_ONLY says otherwise.
// Written in Node so that it does not depend on any particular shell.
import { build } from 'vite'

if (!process.env.VITE_DEMO_ONLY?.trim()) process.env.VITE_DEMO_ONLY = 'true'
console.log(`VITE_DEMO_ONLY=${process.env.VITE_DEMO_ONLY}`)
await build()
