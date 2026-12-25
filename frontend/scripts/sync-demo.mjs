// Copies the labelled demonstration data and synthetic images from the backend
// into public/demo/, so the site can run without FastAPI (VITE_DEMO_ONLY=true).
//   npm run demo:sync    copy the files
//   npm run demo:check   only report whether the copies are up to date
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const SETS = [
  { from: '../backend/data/demo', to: 'public/demo/data', ext: '.json' },
  { from: '../backend/samples', to: 'public/demo/samples', ext: '.jpg' },
]
const checkOnly = process.argv.includes('--check')
// Ignore Windows/Unix line-ending differences in JSON.
const read = (f, ext) => (ext === '.json' ? fs.readFileSync(f, 'utf8').replace(/\r\n/g, '\n') : fs.readFileSync(f, 'latin1'))

let count = 0
const stale = []
for (const { from, to, ext } of SETS) {
  const src = path.join(root, from)
  const dst = path.join(root, to)
  for (const name of fs.readdirSync(src).filter((n) => n.endsWith(ext))) {
    const a = path.join(src, name)
    const b = path.join(dst, name)
    if (ext === '.json' && JSON.parse(fs.readFileSync(a, 'utf8')).meta?.source !== 'demo') throw new Error(`${name} is not labelled as demo data`)
    count += 1
    if (fs.existsSync(b) && read(a, ext) === read(b, ext)) continue
    stale.push(`${to}/${name}`)
    if (!checkOnly) {
      fs.mkdirSync(dst, { recursive: true })
      fs.copyFileSync(a, b)
    }
  }
}
if (checkOnly && stale.length) {
  console.error(`Out of date (run "npm run demo:sync"):\n  ${stale.join('\n  ')}`)
  process.exit(1)
}
console.log(checkOnly ? `All ${count} demo files are up to date.` : `Copied ${stale.length} of ${count} demo files.`)
