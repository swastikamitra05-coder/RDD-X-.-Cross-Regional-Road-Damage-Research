import assert from 'node:assert/strict'
import test from 'node:test'
import { isTrue } from '../src/api/setting.js'

test('"true" is recognised despite capitals and spaces', () => {
  for (const v of ['true', 'TRUE', 'True', ' true ', '\ttrue\n']) assert.equal(isTrue(v), true, JSON.stringify(v))
})

test('everything else means off', () => {
  for (const v of [undefined, null, '', ' ', 'false', 'FALSE', ' false ', '0', '1', 'yes', 'truee']) {
    assert.equal(isTrue(v), false, JSON.stringify(v))
  }
})
