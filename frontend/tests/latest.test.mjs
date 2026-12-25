// Run with: npm test   (Node's built-in test runner, no extra packages)
import assert from 'node:assert/strict'
import test from 'node:test'
import { createLatest } from '../src/api/latest.js'

test('a new request cancels the previous one', () => {
  const latest = createLatest()
  const a = latest.begin()
  const b = latest.begin()
  assert.equal(a.aborted, true)
  assert.equal(b.aborted, false)
})

test('an image that is still loading is known until it is ready', () => {
  const latest = createLatest()
  assert.equal(latest.isChoosing(), false)
  const a = latest.begin(true)
  assert.equal(latest.isChoosing(), true)
  latest.chosen(a)
  assert.equal(latest.isChoosing(), false)
  assert.equal(a.aborted, false)
})

test('an outdated image cannot end the loading state of a newer one', () => {
  const latest = createLatest()
  const a = latest.begin(true)
  const b = latest.begin(true)
  latest.chosen(a)
  assert.equal(latest.isChoosing(), true)
  latest.chosen(b)
  assert.equal(latest.isChoosing(), false)
})

test('an ordinary request or leaving the page ends the loading state', () => {
  const latest = createLatest()
  latest.begin(true)
  latest.begin()
  assert.equal(latest.isChoosing(), false)
  const c = latest.begin(true)
  latest.cancel()
  assert.equal(c.aborted, true)
  assert.equal(latest.isChoosing(), false)
})
