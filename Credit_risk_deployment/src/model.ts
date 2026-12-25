import weights from './weights.json' with { type: 'json' }
import research from './research.json' with { type: 'json' }

export const { fields, examples, background } = research
export const { threshold, source } = weights
const cats = [1, 2, 3, 5, 6, 7, 8, 9, 10]
export const months = ['September', 'August', 'July', 'June', 'May', 'April']
export const names = [
  'Credit limit',
  'Recorded sex',
  'Education',
  'Marital status',
  'Age',
  ...months.map((m) => m + ' repayment status'),
  ...months.map((m) => m + ' bill'),
  ...months.map((m) => m + ' payment'),
]
export const choices: Record<number, string[]> = {
  1: ['Male', 'Female'],
  2: ['Graduate school', 'University', 'High school', 'Other'],
  3: ['Married', 'Single', 'Other'],
  5: [
    'No consumption',
    'Paid duly',
    'Revolving credit',
    ...Array.from({ length: 9 }, (_, i) => i + 1 + ' mo. late'),
  ],
}
export const num = (v: number) => v.toLocaleString('en-US')
export const pct = (v: number) =>
  (100 * v).toFixed(Math.abs(100 * v - threshold) < 0.05 ? 2 : 1) + '%'
export const pp = (v: number) =>
  (v >= 0 ? '+' : '−') + (Math.abs(v) * 100).toFixed(2) + ' pp'
export const display = (i: number, v: number) =>
  i === 0 || i > 10
    ? 'NT$' + num(v)
    : i === 4
      ? v + ' years'
      : i >= 5
        ? choices[5][v + 2]
        : choices[i][v - 1]
export function validate(row: number[]) {
  if (row.length !== 23) return 'Expected 23 fields.'
  for (let i = 0; i < 23; i++) {
    const [lo, hi] =
      i < 5
        ? [
            [1, 10000000],
            [1, 2],
            [1, 4],
            [1, 3],
            [18, 100],
          ][i]
        : i < 11
          ? [-2, 9]
          : [i < 17 ? -10000000 : 0, 10000000]
    if (!Number.isInteger(row[i]) || row[i] < lo || row[i] > hi)
      return names[i] + ' must be an integer from ' + lo + ' to ' + hi + '.'
  }
  return ''
}

const sum = (a: number[]) => a.reduce((r, x) => r + x, 0)
const positive = (x: number) => Math.max(x, 0)
function moments(a: number[]) {
  const m = sum(a) / 6
  return [
    m,
    Math.sqrt(sum(a.map((x) => (x - m) ** 2)) / 6),
    sum(a.map((x, i) => x * (2.5 - i))) / 17.5,
  ]
}
export function encode(x: number[]) {
  const d = x.slice(5, 11).map(positive),
    b = x.slice(11, 17),
    p = x.slice(17),
    due = b.map(positive)
  const a = [
    x[0],
    x[4],
    ...b,
    ...p,
    d.filter((v) => v > 0).length,
    d.filter((v) => v >= 2).length,
    Math.max(...d),
    moments(d)[0],
    moments(d)[2],
    ...moments(b),
    ...moments(p),
    due[0] / x[0],
    sum(due) / 6 / x[0],
    sum(p) / (sum(due) + 1),
    x[0] - due[0],
    b[0] - b[1],
    p[0] - p[1],
    p.filter((v) => v === 0).length,
  ]
  const h = a.map(
    (v, i) =>
      (Math.sign(v) * Math.log1p(Math.abs(v)) - weights.mean[i]) /
      weights.scale[i],
  )
  cats.forEach((idx, i) =>
    weights.cats[i].forEach((n) => h.push(+(n === x[idx]))),
  )
  return h
}
const layers = weights.layers as [number[][], number[]][]
export function predict(row: number[]) {
  let h = encode(row)
  for (let k = 0; k < layers.length; k++) {
    const [w, b] = layers[k],
      next = b.slice()
    for (let i = 0; i < w.length; i++) {
      let v = b[i]
      for (let j = 0; j < h.length; j++) v += w[i][j] * h[j]
      next[i] = k === layers.length - 1 ? v : positive(v)
    }
    h = next
  }
  return (
    1 /
    (1 +
      Math.exp(
        -(
          Math.max(-16.11809555, Math.min(16.11809555, h[0])) *
            weights.calibration[0] +
          weights.calibration[1]
        ),
      ))
  )
}
function random(seed: number) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
export function rank(values: number[]) {
  return values
    .map((v, i) => ({ v, i }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
}
// Interventional permutation SHAP. Average paired forward/reverse paths across the reference set.
export function shap(row: number[]) {
  const rng = random(42),
    values = row.map(() => 0),
    n = background.length * 2
  let base = 0
  for (const ref of background) {
    const order = row.map((_, i) => i)
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1))
      ;[order[i], order[j]] = [order[j], order[i]]
    }
    for (let reverse = 0; reverse < 2; reverse++) {
      const x = ref.slice()
      let prev = predict(x)
      base += prev / n
      for (const i of order) {
        x[i] = row[i]
        const current = predict(x)
        values[i] += (current - prev) / n
        prev = current
      }
      order.reverse()
    }
  }
  return { base, values }
}
// LIME with binary feature retention, locality weighting and a ridge-stabilised linear fit.
export function lime(row: number[]) {
  const rng = random(314),
    n = 24
  const a = Array.from({ length: n }, () => Array(n + 1).fill(0) as number[])
  const samples = [] as { z: number[]; w: number; y: number }[]
  for (let k = 0; k < 768; k++) {
    const ref = background[k % background.length],
      z = [
        1,
        ...row.map((_, i) => +(k === 0 || rng() < 0.65 || ref[i] === row[i])),
      ]
    const y = predict(row.map((v, i) => (z[i + 1] ? v : ref[i])))
    const w = Math.exp(-(n - sum(z)) / 6)
    samples.push({ z, w, y })
    for (let i = 0; i < n; i++)
      if (z[i]) {
        for (let j = 0; j < n; j++) a[i][j] += w * z[j]
        a[i][n] += w * y
      }
  }
  for (let i = 1; i < n; i++) a[i][i] += 0.1
  for (let i = 0; i < n; i++) {
    const pivot = a[i][i]
    for (let j = i; j <= n; j++) a[i][j] /= pivot
    for (let r = 0; r < n; r++)
      if (r !== i) {
        const f = a[r][i]
        for (let j = i; j <= n; j++) a[r][j] -= a[i][j] * f
      }
  }
  const beta = a.map((r) => r[n]),
    mean = sum(samples.map((s) => s.w * s.y)) / sum(samples.map((s) => s.w))
  const sse = sum(
    samples.map((s) => s.w * (s.y - sum(s.z.map((v, i) => v * beta[i]))) ** 2),
  )
  const sst = sum(samples.map((s) => s.w * (s.y - mean) ** 2))
  return { values: beta.slice(1), r2: 1 - sse / Math.max(1e-12, sst) }
}
