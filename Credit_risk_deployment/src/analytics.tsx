import { useState } from 'react'
import {
  UsersRound,
  RotateCcw,
  SlidersHorizontal,
  Lightbulb,
  ChartNoAxesCombined,
  BookOpen,
  CheckCircle2,
  Download,
} from 'lucide-react'
import { Heading, Hero, Segments, Select, saveFile } from './ui'
import { threshold, source, examples, predict, num, pct } from './model'
import data from './research.json' with { type: 'json' }

const recorded: Record<number, number[]> = {
  10: [4115, 1206],
  16: [2861, 1032],
  23: [1881, 854],
  45: [770, 505],
  50: [679, 460],
}
const recordedSteps = Object.keys(recorded).map(Number)
const total = 6000,
  defaults = 1327
function measures([count, tp]: number[]) {
  return {
    count,
    tp,
    missed: defaults - tp,
    fp: count - tp,
    recall: tp / defaults,
    precision: count ? tp / count : 0,
  }
}
function Compare({
  t,
  reference = false,
  original,
}: {
  t: number
  reference?: boolean
  original: boolean
}) {
  const r = measures(original ? recorded[t] : data.policies[t])
  return (
    <section className={'panel comparison ' + (!reference ? 'selected' : '')}>
      <div className="panelHeading">
        <h2>
          {reference ? <UsersRound /> : <SlidersHorizontal />}
          {reference ? 'Fixed threshold' : 'Selected threshold'}
        </h2>
        <strong>{t}%</strong>
      </div>
      {[
        ['Accounts flagged', num(r.count)],
        ['Defaults detected', num(r.tp)],
        ['Defaults missed', num(r.missed)],
        ['False positives', num(r.fp)],
        ['Recall', pct(r.recall)],
        ['Precision', r.count ? pct(r.precision) : '—'],
      ].map(([label, v]) => (
        <div key={label} className="compareRow">
          <span>{label}</span>
          <b>{v}</b>
        </div>
      ))}
    </section>
  )
}
export function Policy() {
  const [original, useOriginal] = useState(false),
    [t, setT] = useState(threshold)
  const get = (i: number) => measures(original ? recorded[i] : data.policies[i])
  const r = get(t),
    base = get(50),
    delta = r.count - base.count,
    found = r.tp - base.tp
  const key = original ? 23 : threshold
  const message =
    t === 50
      ? 'Both policies use the same threshold.'
      : (t < 50 ? 'Lowering' : 'Raising') +
        ' the threshold ' +
        (delta >= 0 ? 'adds ' : 'removes ') +
        num(Math.abs(delta)) +
        ' reviews and identifies ' +
        num(Math.abs(found)) +
        (found >= 0 ? ' more' : ' fewer') +
        ' defaults.'
  return (
    <>
      <Heading title="Policy simulator">
        <Segments
          items={['App model', 'Colab results']}
          active={+original}
          change={(i) => {
            useOriginal(!!i)
            setT(i ? 23 : threshold)
          }}
        />
        <button className="secondary" onClick={() => setT(key)}>
          <RotateCcw />
          Reset
        </button>
      </Heading>
      <Hero>
        <div className="metric">
          <span>Review threshold</span>
          <strong>{t}%</strong>
        </div>
        <div className="sliderZone">
          {original ? (
            <div className="steps">
              {recordedSteps.map((i) => (
                <button key={i} aria-pressed={i === t} onClick={() => setT(i)}>
                  {i}%
                </button>
              ))}
            </div>
          ) : (
            <>
              <input
                aria-label="Review threshold"
                type="range"
                min="0"
                max="100"
                value={t}
                onChange={(e) => setT(+e.target.value)}
                style={{
                  background:
                    'linear-gradient(to right,#617aff ' +
                    t +
                    '%, #555786 ' +
                    t +
                    '%)',
                }}
              />
              <div className="ticks">
                <span>0%</span>
                <span>100%</span>
              </div>
            </>
          )}
          <div>
            {original
              ? 'Five thresholds recorded in Colab.'
              : 'Flag accounts at or above this probability.'}
          </div>
        </div>
      </Hero>
      <div className="grid">
        <Compare t={50} original={original} reference />
        <Compare t={t} original={original} />
      </div>
      <div className="insight" aria-live="polite">
        <Lightbulb />
        {message}
      </div>
      <p className="muted">
        6,000 test accounts · 1,327 observed defaults ·{' '}
        {original ? 'Original Colab run' : source} · Validation F1 threshold{' '}
        {key}%. Simulation changes stay on this page.
      </p>
    </>
  )
}
export function Portfolio({ choose }: { choose: (i: number) => void }) {
  const [filter, update] = useState(0),
    [bin, focus] = useState(-1)
  const r = measures(data.policies[threshold]),
    [neg, pos] = data.histogram
  const rows = examples
    .map((x, i) => ({ i, x, p: predict(x) }))
    .filter((a) => !filter || (filter === 1) === a.p >= threshold / 100)
    .sort((a, b) => b.p - a.p)
  return (
    <>
      <Heading title="Portfolio">
        <button
          className="secondary"
          onClick={() =>
            saveFile(
              'portfolio.csv',
              [
                'probability_lower_bound,probability_upper_bound,no_default,default',
                ...neg.map((v, i) =>
                  [i / 10, (i + 1) / 10, v, pos[i]].join(','),
                ),
              ].join('\n'),
            )
          }
        >
          <Download />
          Export distribution
        </button>
      </Heading>
      <Hero>
        <div className="metric">
          <span>Held-out accounts</span>
          <strong>6,000</strong>
          <span className="under">20% of 30,000 customers</span>
        </div>
        <div className="metric">
          <span>Observed default rate</span>
          <strong>{pct(defaults / total)}</strong>
          <span className="under">1,327 defaults</span>
        </div>
      </Hero>
      <div className="grid reviewGrid">
        <section className="panel">
          <h2>Default probability distribution</h2>
          <div className="legend">
            <span>No default</span>
            <span>Observed default</span>
          </div>
          <div className="hist">
            {neg.map((v, i) => (
              <button
                key={i}
                aria-label={
                  i * 10 +
                  ' to ' +
                  (i + 1) * 10 +
                  ' percent, ' +
                  v +
                  ' non-defaults and ' +
                  pos[i] +
                  ' defaults'
                }
                aria-pressed={bin === i}
                onMouseEnter={() => focus(i)}
                onFocus={() => focus(i)}
                onClick={() => focus(i)}
              >
                <div className="column">
                  <div className="pos" style={{ height: pos[i] / 20 + '%' }} />
                  <div className="neg" style={{ height: v / 20 + '%' }} />
                </div>
                <span>{10 * i}%</span>
              </button>
            ))}
          </div>
          <p className="muted" aria-live="polite">
            {bin < 0
              ? 'Select a bar for the account count in each 10-point range.'
              : bin * 10 +
                '–' +
                (bin + 1) * 10 +
                '% · ' +
                num(neg[bin] + pos[bin]) +
                ' accounts · ' +
                num(pos[bin]) +
                ' defaults'}
          </p>
        </section>
        <section className="panel">
          <h2>
            <UsersRound />
            Review workload
          </h2>
          <p>
            At the {threshold}% review threshold, the app model flags{' '}
            {pct(r.count / total)} of test accounts.
          </p>
          {[
            ['Flagged', num(r.count)],
            ['Defaults detected', num(r.tp)],
            ['Defaults missed', num(r.missed)],
            ['Recall', pct(r.recall)],
          ].map(([label, value]) => (
            <div className="compareRow" key={label}>
              <span>{label}</span>
              <b>{value}</b>
            </div>
          ))}
        </section>
      </div>
      <section className="panel spaced">
        <div className="panelHeading">
          <h2>Sample accounts</h2>
          <Select
            label="Filter examples"
            value={filter}
            onChange={(v) => update(+v)}
          >
            <option value={0}>All examples</option>
            <option value={1}>Flagged</option>
            <option value={2}>Below threshold</option>
          </Select>
        </div>
        <p className="muted">
          These eight modified examples are for exploration. The charts above
          use the full test set.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Account</th>
                <th>Credit limit</th>
                <th>September bill</th>
                <th>Probability</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ x, p, i }) => (
                <tr key={i}>
                  <td>
                    <button className="link" onClick={() => choose(i)}>
                      Sample {String(i + 1).padStart(2, '0')}
                    </button>
                  </td>
                  <td>NT${num(x[0])}</td>
                  <td>NT${num(x[11])}</td>
                  <td>{pct(p)}</td>
                  <td>
                    <span
                      className={
                        'status ' + (p >= threshold / 100 ? 'review' : 'clear')
                      }
                    >
                      {p >= threshold / 100 ? 'Flagged' : 'Below threshold'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
const results: [string, string, number, number, number, number][] = [
  ['Dummy', 'Original', 0.2212, 0.5, 0, 0],
  ['Logistic Regression', 'Original', 0.5305, 0.7701, 0.4605, 0.3534],
  ['Logistic Regression', 'Weighted', 0.5238, 0.7709, 0.5285, 0.6149],
  ['Random Forest', 'Original', 0.5533, 0.7791, 0.4567, 0.3474],
  ['Random Forest', 'Weighted', 0.5507, 0.7789, 0.535, 0.6127],
  ['XGBoost', 'Original', 0.5554, 0.7797, 0.4636, 0.3602],
  ['XGBoost', 'Weighted', 0.5558, 0.781, 0.5351, 0.6375],
  ['LightGBM', 'Original', 0.556, 0.7791, 0.4702, 0.3625],
  ['LightGBM', 'Weighted', 0.5544, 0.7791, 0.5398, 0.6285],
  ['MLP', 'Weighted', 0.5577, 0.7812, 0.5336, 0.6375],
  ['Tabular ResNet', 'Weighted', 0.5596, 0.7802, 0.5295, 0.6586],
  ['FT-Transformer', 'Weighted', 0.5524, 0.7787, 0.5242, 0.636],
  ['Temporal CNN', 'Weighted', 0.557, 0.7794, 0.5348, 0.6398],
  ['TabNet', 'Weighted', 0.4765, 0.7238, 0.5024, 0.5916],
]
export function Performance() {
  const [mode, change] = useState(0),
    [sort, order] = useState(3)
  const path = (mode ? data.pr : data.roc)
    .map(([a, b]) => [a * 390 + 37, 216 - b * 200].join(','))
    .join(' ')
  const r = measures(data.policies[threshold])
  return (
    <>
      <Heading title="Model performance">
        <div className="stamp">
          <ChartNoAxesCombined size={19} />
          {source} · Weighted MLP
        </div>
      </Heading>
      <Hero>
        <div className="metric">
          <span>ROC-AUC</span>
          <strong>{data.auc.toFixed(4)}</strong>
        </div>
        <div className="metric">
          <span>Average precision</span>
          <strong>{data.ap.toFixed(4)}</strong>
        </div>
      </Hero>
      <div className="grid reviewGrid">
        <section className="panel">
          <div className="panelHeading">
            <h2>Test curves</h2>
            <Segments
              items={['ROC', 'Precision–recall']}
              active={mode}
              change={change}
            />
          </div>
          <div className="axis">
            {mode ? 'Precision' : 'True positive rate'}
          </div>
          <svg
            className="curve"
            viewBox="0 0 446 244"
            role="img"
            aria-label={mode ? 'Precision recall curve' : 'ROC curve'}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <path d={`M37 ${216 - t * 200}h390`} stroke="#dfe1f0" />
                <text x="29" y={220 - t * 200} textAnchor="end">
                  {t}
                </text>
                <text x={37 + t * 390} y="235" textAnchor="middle">
                  {t}
                </text>
              </g>
            ))}
            <path
              d={mode ? 'M37 171.77H427' : 'M37 216L427 16'}
              stroke="#9b9eb9"
              strokeDasharray="5 4"
            />
            <polyline
              points={path}
              stroke="#233def"
              strokeWidth="3"
              fill="none"
              strokeLinejoin="round"
            />
          </svg>
          <div className="axis center">
            {mode ? 'Recall' : 'False positive rate'}
          </div>
        </section>
        <section className="panel">
          <h2>
            <CheckCircle2 />
            Held-out evaluation
          </h2>
          <p className="muted">
            6,000 accounts · {threshold}% review threshold
          </p>
          {[
            ['Precision', pct(r.precision)],
            ['Recall', pct(r.recall)],
            ['F1 score', ((2 * r.tp) / (r.count + defaults)).toFixed(4)],
            ['Brier score', data.brier.toFixed(4)],
            ['True negatives', num(total - defaults - r.fp)],
            ['False positives', num(r.fp)],
          ].map(([label, v]) => (
            <div className="compareRow" key={label}>
              <span>{label}</span>
              <b>{v}</b>
            </div>
          ))}
        </section>
      </div>
      <section className="panel spaced">
        <div className="panelHeading">
          <h2>
            <BookOpen />
            Original Colab benchmarks
          </h2>
          <Select label="Sort models" value={sort} onChange={(v) => order(+v)}>
            {['AP', 'ROC-AUC', 'F1', 'Recall'].map((m, i) => (
              <option key={i} value={i + 2}>
                Sort by {m}
              </option>
            ))}
          </Select>
        </div>
        <p>
          Colab selected the weighted MLP by validation average precision. It
          achieved 0.7812 test ROC-AUC. The table shows the notebook’s separate
          model audit, before the selected model’s calibration and threshold
          adjustment.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {['Model', 'Training', 'AP', 'ROC-AUC', 'F1', 'Recall'].map(
                  (v) => (
                    <th key={v}>{v}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {[...results]
                .sort((a, b) => Number(b[sort]) - Number(a[sort]))
                .map((row) => (
                  <tr
                    key={row[0] + row[1]}
                    className={row[0] === 'MLP' ? 'highlight' : ''}
                  >
                    {row.map((v, i) => (
                      <td key={i}>
                        {typeof v === 'number' ? v.toFixed(4) : v}
                      </td>
                    ))}
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
