import { predict } from './model.ts'
export const server = !!document.querySelector('meta[name="lens-api"]')
export async function score(rows: number[][]) {
  if (!server) return rows.map(predict)
  const single = rows.length === 1
  const records = rows.map((values) => ({ values }))
  const res = await fetch('/api/' + (single ? 'predict' : 'batch'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(single ? records[0] : { accounts: records }),
  })
  if (!res.ok)
    throw new Error(
      'The scoring API did not accept this request. Check your values and retry.',
    )
  const data = await res.json()
  const probabilities = (single ? [data] : data).map(
    (r: { probability: number }) => r.probability,
  ) as number[]
  if (
    probabilities.length !== rows.length ||
    probabilities.some(
      (p, i) => !Number.isFinite(p) || Math.abs(p - predict(rows[i])) > 1e-6,
    )
  )
    throw new Error(
      'Model versions differ. Reload the application and try again.',
    )
  return probabilities
}
