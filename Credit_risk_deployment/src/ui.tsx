import React, { useEffect, useRef } from 'react'
import { X, ChevronDown } from 'lucide-react'

export function Wave() {
  return (
    <svg
      className="wave"
      aria-hidden
      viewBox="0 0 670 260"
      preserveAspectRatio="none"
    >
      <defs>
        <linearGradient id="lines">
          <stop stopColor="#3743ff" stopOpacity="0" />
          <stop offset=".23" stopColor="#4655ff" />
          <stop offset=".58" stopColor="#99b9ff" />
          <stop offset=".8" stopColor="#5765ff" />
          <stop offset="1" stopColor="#4162fc" />
        </linearGradient>
        <linearGradient id="second">
          <stop stopColor="#5a50ff" stopOpacity="0" />
          <stop offset=".47" stopColor="#6167ff" />
          <stop offset=".75" stopColor="#8a9cff" />
          <stop offset="1" stopColor="#4752fa" />
        </linearGradient>
      </defs>
      <g fill="none" stroke="url(#lines)" strokeWidth=".95">
        {Array.from({ length: 55 }, (_, i) => {
          const t = i / 54
          return (
            <path
              key={i}
              opacity={0.46 + 0.52 * (1 - t)}
              d={`M0 ${167 + t * 137} C150 ${310 + 60 * t} 180 ${-10 + 290 * t} 354 ${94 + 37 * t} S570 ${57 - 136 * t} 705 ${-10 + 285 * t}`}
            />
          )
        })}
      </g>
      <g fill="none" stroke="url(#second)" strokeWidth=".8">
        {Array.from({ length: 48 }, (_, i) => {
          const t = i / 47
          return (
            <path
              key={i}
              opacity={0.5 + 0.34 * t}
              d={`M40 ${330 - t * 100} C240 ${268 - t * 18} 320 ${302 - t * 335} 470 ${107 + t * 8} S620 ${-80 + 210 * t} 710 ${10 + 282 * t}`}
            />
          )
        })}
      </g>
    </svg>
  )
}
export function Hero({ children }: { children: React.ReactNode }) {
  return (
    <section className="hero">
      <Wave />
      <div className="heroContent">{children}</div>
    </section>
  )
}
export function Heading({
  title,
  children,
}: {
  title: string
  children?: React.ReactNode
}) {
  return (
    <div className="heading">
      <div>
        <div className="kicker">Credit risk</div>
        <h1>{title}</h1>
      </div>
      <div className="tools">{children}</div>
    </div>
  )
}
export function Select({
  label,
  value,
  onChange,
  children,
  icon,
}: {
  label: string
  value: string | number
  onChange: (val: string) => void
  children: React.ReactNode
  icon?: React.ReactNode
}) {
  return (
    <div className={'select ' + (icon ? 'hasIcon' : '')}>
      {icon}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {children}
      </select>
      <ChevronDown size={17} />
    </div>
  )
}
export function Modal({
  title,
  children,
  close,
  wide = false,
}: {
  title: string
  children: React.ReactNode
  close: () => void
  wide?: boolean
}) {
  const el = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = el.current!
    d.showModal()
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = ''
      d.close()
    }
  }, [])
  return (
    <dialog
      ref={el}
      className={wide ? 'wide' : ''}
      aria-label={title}
      onCancel={close}
      onClick={(e) => {
        if (e.target === el.current) close()
      }}
    >
      <div className="modalHead">
        <h2>{title}</h2>
        <button className="iconBtn" onClick={close} aria-label="Close">
          <X size={22} />
        </button>
      </div>
      <div className="modalBody">{children}</div>
    </dialog>
  )
}
export function saveFile(name: string, text: string, type = 'text/csv') {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 3000)
}
export function Segments({
  items,
  active,
  change,
}: {
  items: string[]
  active: number
  change: (v: number) => void
}) {
  return (
    <div className="segments">
      {items.map((label, i) => (
        <button
          key={label}
          aria-pressed={i === active}
          onClick={() => change(i)}
        >
          {label}
        </button>
      ))}
    </div>
  )
}
