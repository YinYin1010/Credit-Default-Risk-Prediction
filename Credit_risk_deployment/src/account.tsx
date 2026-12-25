import { useMemo, useState } from 'react'
import {
  UserRound,
  Landmark,
  ReceiptText,
  CreditCard,
  FileText,
  SlidersHorizontal,
  Files,
  Download,
  CalendarDays,
  ChevronDown,
  ChevronUp,
  MessagesSquare,
  Info,
} from 'lucide-react'
import {
  names,
  display,
  pct,
  pp,
  rank,
  shap,
  lime,
  threshold,
  source,
  examples,
} from './model.ts'
import { Heading, Hero, Modal, Select, Segments, saveFile } from './ui'
import { Editor, Batch, History } from './inputs'

export type Selection = { index: number; row: number[]; p: number }
type Props = {
  selection: Selection
  set: (s: Selection) => void
  choose: (index: number) => void
  policy: () => void
}
const sampleName = (i: number) =>
  'Sample account ' + String(i + 1).padStart(2, '0')
const questions = [
  'Why this result?',
  'Do SHAP and LIME agree?',
  'How does the policy affect it?',
  'What can I change?',
]
export function Account({ selection, set, choose, policy }: Props) {
  const { row, p, index } = selection
  const [modal, show] = useState(''),
    [method, change] = useState(0),
    [expanded, expand] = useState(false),
    [question, ask] = useState(0)
  const [sh, li] = useMemo(() => [shap(row), lime(row)], [row])
  const sr = rank(sh.values),
    lr = rank(li.values),
    top = method === 0 ? sr : lr
  const flagged = p >= threshold / 100,
    diff = Math.abs(p * 100 - threshold)
  const close = () => show(''),
    apply = (row: number[], p: number) => set({ index: -1, row, p })
  const label = index < 0 ? 'Custom scenario' : sampleName(index)
  const headline =
    diff < 0.05
      ? 'The estimate is within 0.05 percentage points of the review threshold.'
      : 'The estimate is ' +
        diff.toFixed(1) +
        ' percentage points ' +
        (flagged ? 'above' : 'below') +
        ' the review threshold.'
  const why = (i: number) =>
    names[sr[i].i] +
    ' (' +
    display(sr[i].i, row[sr[i].i]) +
    ') ' +
    (sr[i].v >= 0 ? 'raised' : 'lowered') +
    ' the estimate by ' +
    (Math.abs(sr[i].v) * 100).toFixed(2) +
    ' pp.'
  const common = sr
    .slice(0, 5)
    .filter((a) => lr.slice(0, 5).some((b) => b.i === a.i))
  const answers = [
    headline +
      ' ' +
      why(0) +
      ' ' +
      why(1) +
      ' SHAP compares the estimate with a ' +
      pct(sh.base) +
      ' reference average.',
    'The two methods share ' +
      common.length +
      ' of their top five factors.' +
      (common.length
        ? ' Both highlight ' +
          common.map((a) => names[a.i].toLowerCase()).join(', ') +
          '.'
        : '') +
      ' LIME fits a local approximation with a weighted R² of ' +
      li.r2.toFixed(2) +
      '.',
    'At a 50% threshold this account ' +
      (p >= 0.5 ? 'would' : 'would not') +
      ' be flagged. At ' +
      threshold +
      '% it ' +
      (flagged ? 'is' : 'is not') +
      ' flagged. Moving the threshold changes the review queue, while the estimate stays at ' +
      pct(p) +
      '.',
    'In the what-if assessment, edit a bill, payment or repayment status and compare the two estimates. This is a model sensitivity check. It does not establish cause and effect.',
  ]
  const report = () =>
    saveFile(
      'account_review.txt',
      [
        'LENDING LENS',
        label,
        'Weighted MLP · ' + source,
        'Next-month default probability ' + pct(p),
        'Review threshold ' + threshold + '%',
        headline,
        answers[1],
        '',
        'SHAP (percentage points) · reference ' + pct(sh.base),
        ...sr.map(
          (a) => names[a.i] + '   ' + display(a.i, row[a.i]) + '   ' + pp(a.v),
        ),
        '',
        'LIME (local coefficient)',
        ...lr.map((a) => names[a.i] + '   ' + a.v.toFixed(5)),
        '',
        'Historical research only. Model associations do not establish causality.',
      ].join('\n'),
      'text/plain',
    )
  return (
    <>
      <Heading title="Account review">
        <Select
          icon={<UserRound size={19} />}
          label="Choose an account"
          value={index}
          onChange={(v) => choose(+v)}
        >
          {index < 0 && <option value={-1}>Custom scenario</option>}
          {examples.map((_, i) => (
            <option value={i} key={i}>
              {sampleName(i)}
            </option>
          ))}
        </Select>
        <button
          className="primary"
          onClick={() => choose((index + 1) % examples.length)}
        >
          Next example
        </button>
      </Heading>
      <Hero>
        <div className="metric" aria-live="polite">
          <span>Next-month default probability</span>
          <strong>{pct(p)}</strong>
          <span className={'status ' + (flagged ? 'review' : 'clear')}>
            {flagged ? 'Flagged for review' : 'Below threshold'}
          </span>
        </div>
        <div className="metric">
          <span>Review threshold</span>
          <strong>{threshold}.0%</strong>
          <button className="explore" onClick={policy}>
            Explore policy
          </button>
        </div>
      </Hero>
      <div className="grid reviewGrid">
        <section className="panel factors">
          <div className="panelHeading">
            <h2>What influenced this prediction?</h2>
            <Segments
              items={['SHAP', 'LIME']}
              active={method}
              change={change}
            />
          </div>
          <div className="factorList">
            {top.slice(0, expanded ? 23 : 3).map(({ i, v }) => {
              const Icon =
                i === 0
                  ? Landmark
                  : i >= 17
                    ? CreditCard
                    : i >= 11
                      ? ReceiptText
                      : i < 5
                        ? UserRound
                        : CalendarDays
              return (
                <div key={i} className="factor">
                  <div className="tile">
                    <Icon size={21} />
                  </div>
                  <div>
                    {names[i]}
                    <small>{display(i, row[i])}</small>
                  </div>
                  <b className={v >= 0 ? 'orange' : 'green'}>
                    {method
                      ? (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(3)
                      : pp(v)}
                  </b>
                </div>
              )
            })}
          </div>
          <div className="minor">
            <button className="muted method" onClick={() => show('method')}>
              {method
                ? 'Local weights · R² ' + li.r2.toFixed(2)
                : 'pp = percentage points'}
              <Info size={15} />
            </button>
            <button
              className="link"
              onClick={() => expand(!expanded)}
              aria-expanded={expanded}
            >
              {expanded ? 'Show less' : 'All factors'}
              {expanded ? <ChevronUp /> : <ChevronDown />}
            </button>
          </div>
        </section>
        <section className="panel analyst">
          <h2>
            <FileText />
            Analyst summary
          </h2>
          <p className="lead">{headline}</p>
          <p>
            {why(0)} {why(1)}
          </p>
          <button className="link history" onClick={() => show('history')}>
            <CalendarDays />
            View six-month history
          </button>
        </section>
      </div>
      <div className="accountTools">
        <button className="secondary" onClick={() => show('editor')}>
          <SlidersHorizontal />
          What-if assessment
        </button>
        <button className="secondary" onClick={() => show('batch')}>
          <Files />
          Batch CSV
        </button>
        <button className="secondary" onClick={() => show('qa')}>
          <MessagesSquare />
          Analyst Q&amp;A
        </button>
        <button className="link" onClick={report}>
          <Download />
          Export review
        </button>
      </div>
      {modal === 'history' && (
        <Modal title="Six-month history" wide close={close}>
          <History row={row} />
          <div className="actions">
            <button className="primary" onClick={() => show('editor')}>
              Edit scenario
            </button>
          </div>
        </Modal>
      )}
      {modal === 'editor' && <Editor row={row} close={close} apply={apply} />}
      {modal === 'batch' && <Batch close={close} apply={apply} />}
      {modal === 'method' && (
        <Modal
          title={method ? 'How to read LIME' : 'How to read SHAP'}
          close={close}
        >
          {method ? (
            <>
              <p>
                These coefficients show which features moved the local
                approximation up or down when retained. They are on a
                probability scale and are not additive SHAP contributions.
              </p>
              <p>
                The fit uses 768 perturbed profiles. Its weighted R² is{' '}
                {li.r2.toFixed(2)}. Values closer to 1 mean the approximation
                matched the network more closely in this neighbourhood.
              </p>
            </>
          ) : (
            <>
              <p>
                Starting from a reference average of {pct(sh.base)}, the 23
                contributions sum to the estimate of {pct(p)} before rounding. A
                positive contribution raises the model estimate and a negative
                one lowers it.
              </p>
              <p>
                This permutation approximation uses 64 paths over 32 modified
                reference profiles. Dependent inputs may be combined in
                unrealistic ways.
              </p>
            </>
          )}
          <p>
            These explanations describe model behaviour. They do not establish
            cause and effect.
          </p>
        </Modal>
      )}
      {modal === 'qa' && (
        <Modal title="Analyst Q&A" close={close}>
          <p className="muted">
            Answers are calculated from the current model and explanation values
            using templates.
          </p>
          <div className="questions">
            {questions.map((q, i) => (
              <button
                key={q}
                aria-pressed={question === i}
                onClick={() => ask(i)}
              >
                {q}
              </button>
            ))}
          </div>
          <p className="answer">{answers[question]}</p>
        </Modal>
      )}
    </>
  )
}
