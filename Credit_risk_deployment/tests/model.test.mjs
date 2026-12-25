import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  examples,
  validate,
  shap,
  lime,
  predict,
  threshold,
} from '../src/model.ts'
import research from '../src/research.json' with { type: 'json' }

test('browser matches Python predictions', () => {
  for (const [i, row] of examples.entries()) {
    assert.equal(validate(row), '')
    assert.ok(Math.abs(predict(row) - research.expected[i]) < 1e-9)
  }
})
test('SHAP accounts for the whole score and local fits are finite', () => {
  for (const row of examples) {
    const { base, values } = shap(row)
    assert.equal(values.length, 23)
    assert.ok(
      Math.abs(base + values.reduce((a, b) => a + b, 0) - predict(row)) < 1e-10,
    )
    const fit = lime(row)
    assert.ok(fit.values.every(Number.isFinite))
    assert.ok(Number.isFinite(fit.r2) && fit.r2 <= 1)
  }
})
test('threshold series is monotone and reconciles with the histogram', () => {
  const a = research.policies
  assert.deepEqual(a[0], [6000, 1327])
  assert.deepEqual(a[100], [0, 0])
  assert.ok(threshold > 0 && threshold < 100)
  for (let i = 1; i < a.length; i++)
    for (let j = 0; j < 2; j++) assert.ok(a[i][j] <= a[i - 1][j])
  for (let i = 0; i < 10; i++) {
    const [n, d] = a[i * 10],
      [n2, d2] = a[i * 10 + 10]
    assert.equal(d - d2, research.histogram[1][i])
    assert.equal(n - n2 - d + d2, research.histogram[0][i])
  }
})
test('rejects missing fields and out-of-range payments', () => {
  assert.ok(validate([]))
  assert.ok(validate([...examples[0].slice(0, 22), -1]))
  assert.ok(validate([NaN, ...examples[0].slice(1)]))
})
