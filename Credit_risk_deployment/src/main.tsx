import React, { useState, useEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import { Account, type Selection } from './account'
import { Policy, Portfolio, Performance } from './analytics'
import { examples, source, threshold, predict } from './model'
import { score, server } from './score'
import { Modal } from './ui'
import './styles.css'
const pages = {
  portfolio: 'Portfolio',
  account: 'Account review',
  policy: 'Policy simulator',
  performance: 'Model performance',
}
type Page = keyof typeof pages
const getPage = (): Page => {
  const hash = location.hash.slice(1)
  return Object.hasOwn(pages, hash) ? (hash as Page) : 'account'
}
function App() {
  const [page, update] = useState(getPage),
    [info, toggle] = useState(false),
    [error, warn] = useState('')
  const [selection, set] = useState<Selection>({
    index: 0,
    row: examples[0],
    p: predict(examples[0]),
  })
  const request = useRef(0)
  function go(p: Page) {
    location.hash = p
  }
  async function choose(index: number) {
    const current = ++request.current
    warn('')
    try {
      const [p] = await score([examples[index]])
      if (current !== request.current) return
      set({ index, row: examples[index], p })
      if (getPage() !== 'account') go('account')
    } catch {
      warn(
        'The scoring service is unavailable. The previous account remains visible. Check the FastAPI service and retry.',
      )
    }
  }
  useEffect(() => {
    const change = () => {
      request.current++
      update(getPage())
      window.scrollTo(0, 0)
      warn('')
    }
    window.addEventListener('hashchange', change)
    if (server) choose(0)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    document.title = pages[page] + ' · Lending Lens'
  }, [page])
  return (
    <>
      <header>
        <div className="bar">
          <a className="brand" href="#account">
            <img src="/lens.svg" alt="" />
            Lending Lens
          </a>
          <nav aria-label="Main navigation">
            {(Object.keys(pages) as Page[]).map((id) => (
              <a
                key={id}
                href={'#' + id}
                aria-current={id === page ? 'page' : undefined}
              >
                {pages[id]}
              </a>
            ))}
          </nav>
          <button
            className="avatar"
            aria-label="About Lending Lens"
            title="About Lending Lens"
            onClick={() => toggle(true)}
          >
            YY
          </button>
        </div>
      </header>
      <main>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {page === 'account' ? (
          <Account
            selection={selection}
            choose={choose}
            set={(s) => {
              request.current++
              set(s)
              warn('')
            }}
            policy={() => go('policy')}
          />
        ) : page === 'portfolio' ? (
          <Portfolio choose={choose} />
        ) : page === 'policy' ? (
          <Policy />
        ) : (
          <Performance />
        )}
      </main>
      <footer>
        <div>
          <a
            target="_blank"
            rel="noreferrer"
            href="https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
          >
            UCI Taiwan · 2005
          </a>
        </div>
      </footer>
      {info && (
        <Modal title="About Lending Lens" close={() => toggle(false)}>
          <p>
            Lending Lens estimates next-month default for historical
            Taiwanese credit card accounts. It is unsuitable for making lending
            decisions about people today.
          </p>
          <h3>Model and data</h3>
          <p>
            The app uses a weighted multilayer perceptron ({source}) with
            sigmoid calibration. Its validation F1 threshold is {threshold}%.
            The original Colab benchmarks are labelled separately. Training,
            validation, calibration and testing used 18,000, 3,000, 3,000 and
            6,000 accounts respectively.
          </p>
          <p>
            Examples and explanation references use modified profiles with
            rounded amounts and shuffled demographic fields. The model includes
            demographic variables. A historical random split cannot establish
            fairness or performance in a new population.
          </p>
          <h3>Scoring and privacy</h3>
          <p>
            {server
              ? 'FastAPI scores the submitted records. The browser computes the live preview and explanations.'
              : 'Scoring and explanations run in this browser. Uploaded CSV files stay on your device.'}{' '}
            Use fictional data only. Analyst text uses calculated values and
            templates.
          </p>
          <p className="muted">
            Data adapted from I. C. Yeh, Default of Credit Card Clients, UCI
            Machine Learning Repository, DOI 10.24432/C55S3H.{' '}
            <a
              href="https://creativecommons.org/licenses/by/4.0/"
              target="_blank"
              rel="noreferrer"
            >
              CC BY 4.0
            </a>
            .
          </p>
        </Modal>
      )}
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
