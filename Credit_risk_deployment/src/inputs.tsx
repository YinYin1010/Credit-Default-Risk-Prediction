import { useState } from 'react'
import Papa from 'papaparse'
import { FileDown, Upload, RotateCcw, Download } from 'lucide-react'
import {
  choices,
  display,
  examples,
  fields,
  months,
  names,
  num,
  pct,
  pp,
  predict,
  validate,
  threshold,
} from './model.ts'
import { score, server } from './score'
import { Modal, saveFile, Select } from './ui'
export function History({ row }: { row: number[] }) {
  return (
    <>
      <div className="profile">
        {names.slice(0, 5).map((n, i) => (
          <div key={n}>
            <span>{n}</span>
            <strong>{display(i, row[i])}</strong>
          </div>
        ))}
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>2005</th>
              <th>Bill (NT$)</th>
              <th>Payment (NT$)</th>
              <th>Repayment status</th>
            </tr>
          </thead>
          <tbody>
            {[5, 4, 3, 2, 1, 0].map((i) => (
              <tr key={i}>
                <td>{months[i]}</td>
                <td>{num(row[11 + i])}</td>
                <td>{num(row[17 + i])}</td>
                <td>{display(5 + i, row[5 + i])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
type InputProps = {
  row: number[]
  close: () => void
  apply: (x: number[], p: number) => void
}
export function Editor({ row, close, apply }: InputProps) {
  const [draft, update] = useState(row.map(String)),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const values = draft.map((v) => (v.trim() === '' ? NaN : Number(v))),
    problem = validate(values)
  const change = (i: number, s: string) => {
    const d = draft.slice()
    d[i] = s
    update(d)
    setError('')
  }
  function field(i: number) {
    const menu = choices[i >= 5 && i < 11 ? 5 : i]
    return menu ? (
      <Select value={draft[i]} label={names[i]} onChange={(s) => change(i, s)}>
        {menu.map((n, j) => (
          <option value={j + (i >= 5 ? -2 : 1)} key={n}>
            {n}
          </option>
        ))}
      </Select>
    ) : (
      <input
        aria-label={names[i]}
        type="number"
        step={1}
        value={draft[i]}
        onChange={(e) => change(i, e.target.value)}
      />
    )
  }
  const original = predict(row),
    p = problem ? null : predict(values)
  async function submit() {
    if (problem) return
    setBusy(true)
    try {
      const [prob] = await score([values])
      apply(values, prob)
      close()
    } catch (err) {
      setError((err as Error).message)
      setBusy(false)
    }
  }
  return (
    <Modal wide title="What-if assessment" close={close}>
      <p>
        Change the values to compare model estimates. Use fictional accounts
        only. Monetary amounts are in NT dollars.
      </p>
      <div className="compare">
        <div>
          Current<strong>{pct(original)}</strong>
        </div>
        <div>
          Scenario<strong>{p === null ? '—' : pct(p)}</strong>
        </div>
        <div>
          Difference<strong>{p === null ? '—' : pp(p - original)}</strong>
        </div>
      </div>
      <div className="profile edit">
        {names.slice(0, 5).map((n, i) => (
          <div key={n}>
            <span>{n}</span>
            {field(i)}
          </div>
        ))}
      </div>
      <div className="monthEditor">
        <div className="monthLine label">
          <span>2005</span>
          <span>Bill (NT$)</span>
          <span>Payment (NT$)</span>
          <span>Repayment status</span>
        </div>
        {[5, 4, 3, 2, 1, 0].map((i) => (
          <div key={i} className="monthLine">
            <strong>{months[i]}</strong>
            <div>
              <small>Bill</small>
              {field(11 + i)}
            </div>
            <div>
              <small>Payment</small>
              {field(17 + i)}
            </div>
            <div>
              <small>Status</small>
              {field(5 + i)}
            </div>
          </div>
        ))}
      </div>
      <p className="muted">
        The preview changes with the inputs. It cannot show what would cause a
        customer to default.
      </p>
      {(problem || error) && (
        <p className="error" role="alert">
          {problem || error}
        </p>
      )}
      <div className="actions">
        <button
          className="secondary"
          onClick={() => {
            update(row.map(String))
            setError('')
          }}
        >
          <RotateCcw />
          Reset
        </button>
        <button
          className="primary"
          disabled={busy || !!problem}
          onClick={submit}
        >
          {busy ? 'Scoring…' : 'Review scenario'}
        </button>
      </div>
    </Modal>
  )
}
export function Batch({ close, apply }: Omit<InputProps, 'row'>) {
  const [data, set] = useState<{
      rows: number[][]
      probs: number[]
      name: string
    } | null>(null),
    [error, fail] = useState(''),
    [busy, loading] = useState(false)
  async function parse(file: File) {
    set(null)
    fail('')
    loading(true)
    try {
      if (file.size > 1048576)
        throw Error('The file must be smaller than 1 MB.')
      const csv = Papa.parse<string[]>(await file.text(), {
        skipEmptyLines: 'greedy',
        delimiter: ',',
      })
      if (csv.errors.length)
        throw Error('Invalid CSV. Check the quotation marks and commas.')
      const header = csv.data.shift()?.map((k) => k.trim()) || []
      if (header.length !== 23 || !fields.every((k) => header.includes(k)))
        throw Error(
          'Use the template with the 23 required columns and no customer identifiers.',
        )
      if (!csv.data.length || csv.data.length > 1000)
        throw Error('Include between 1 and 1,000 accounts.')
      const rows = csv.data.map((r, i) => {
        if (r.length !== 23)
          throw Error('Row ' + (i + 2) + ' needs exactly 23 fields.')
        const row = fields.map((f) => {
          const v = r[header.indexOf(f)].trim()
          return /^-?\d+(\.0+)?$/.test(v) ? Number(v) : NaN
        })
        const issue = validate(row)
        if (issue) throw Error('Row ' + (i + 2) + '. ' + issue)
        return row
      })
      set({ rows, probs: await score(rows), name: file.name })
    } catch (err) {
      fail((err as Error).message)
    } finally {
      loading(false)
    }
  }
  return (
    <Modal title="Batch assessment" close={close}>
      <p>
        Use the CSV template to score up to 1,000 fictional accounts.{' '}
        {server
          ? 'The local FastAPI service scores each row.'
          : 'The file stays in your browser.'}
      </p>
      <button
        className="link"
        onClick={() =>
          saveFile('sample_accounts.csv', Papa.unparse([fields, ...examples]))
        }
      >
        <FileDown />
        Download CSV template
      </button>
      <label className="upload">
        <Upload size={26} />
        {busy ? 'Scoring accounts…' : 'Choose a CSV file'}
        <small>23 columns · 1 MB maximum</small>
        <input
          type="file"
          disabled={busy}
          accept=".csv,text/csv"
          onChange={(e) => {
            const f = e.currentTarget.files?.[0]
            e.currentTarget.value = ''
            if (f) parse(f)
          }}
        />
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {data && (
        <>
          <h3>{num(data.rows.length)} accounts scored</h3>
          <p>
            {data.probs.filter((p) => p >= threshold / 100).length} flagged at
            the {threshold}% threshold. Select a row to inspect its explanation.
          </p>
          <div className="scroll batchTable">
            <table>
              <thead>
                <tr>
                  <th>Account</th>
                  <th>Probability</th>
                  <th>Review</th>
                </tr>
              </thead>
              <tbody>
                {data.probs.map((p, i) => (
                  <tr key={i}>
                    <td>
                      <button
                        className="link"
                        onClick={() => {
                          apply(data.rows[i], p)
                          close()
                        }}
                      >
                        Row {i + 1}
                      </button>
                    </td>
                    <td>{pct(p)}</td>
                    <td>
                      {p >= threshold / 100 ? 'Flagged' : 'Below threshold'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button
            className="primary"
            onClick={() =>
              saveFile(
                'lending_lens_scores.csv',
                Papa.unparse([
                  [
                    'account_row',
                    'default_probability',
                    'review_threshold',
                    'flagged',
                  ],
                  ...data.probs.map((p, i) => [
                    i + 1,
                    p.toFixed(8),
                    threshold / 100,
                    p >= threshold / 100,
                  ]),
                ]),
              )
            }
          >
            <Download />
            Export results
          </button>
        </>
      )}
    </Modal>
  )
}
