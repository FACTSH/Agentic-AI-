import { useState } from 'react'

const STAGES = [
  { key: 'situation', label: 'ASSESS', icon: 'A', color: 'text-blue-400 bg-blue-500/20' },
  { key: 'goals', label: 'GOALS', icon: 'G', color: 'text-purple-400 bg-purple-500/20' },
  { key: 'plan', label: 'PLAN', icon: 'P', color: 'text-orange-400 bg-orange-500/20' },
  { key: 'execution_results', label: 'EXECUTE', icon: 'E', color: 'text-green-400 bg-green-500/20' },
]

function formatContent(key, data) {
  if (!data) return <p className="text-gray-500 text-sm">No data</p>

  if (key === 'situation') {
    return (
      <div className="space-y-2">
        {data.concerns?.map((c, i) => (
          <div key={i} className="text-sm">
            {typeof c === 'object' ? (
              <div className="flex justify-between">
                <span className="text-gray-300">{c.type}</span>
                <span className="text-gray-400">
                  severity: {c.severity ?? '--'} | conf: {c.confidence?.toFixed(2) ?? '--'}
                </span>
              </div>
            ) : (
              <span className="text-gray-300">{c}</span>
            )}
          </div>
        ))}
        {data.overall_confidence != null && (
          <p className="text-xs text-gray-400 mt-1">Overall confidence: {data.overall_confidence.toFixed(2)}</p>
        )}
      </div>
    )
  }

  if (key === 'goals') {
    const goals = Array.isArray(data) ? data : []
    return (
      <ol className="list-decimal list-inside space-y-1 text-sm text-gray-300">
        {goals.map((g, i) => <li key={i}>{typeof g === 'string' ? g : JSON.stringify(g)}</li>)}
      </ol>
    )
  }

  if (key === 'plan') {
    const steps = Array.isArray(data) ? data : []
    return (
      <div className="space-y-2">
        {steps.map((s, i) => (
          <div key={i} className="border-l-2 border-gray-600 pl-3 text-sm">
            <p className="text-gray-200">
              Step {s.step ?? i + 1}: {s.description || s.action || '--'}
            </p>
            <p className="text-xs text-gray-500">
              Tool: {s.tool || '--'} | Confidence: {s.confidence?.toFixed?.(2) ?? s.confidence ?? '--'}
            </p>
            {s.reasoning && <p className="text-xs text-gray-400 mt-0.5">{s.reasoning}</p>}
          </div>
        ))}
      </div>
    )
  }

  if (key === 'execution_results') {
    if (typeof data !== 'object') return <pre className="text-sm text-gray-300 whitespace-pre-wrap">{String(data)}</pre>
    return (
      <div className="space-y-2">
        {Object.entries(data).map(([tool, outcome]) => (
          <div key={tool} className="text-sm">
            <p className="text-gray-200 font-medium">{tool}</p>
            <pre className="text-xs text-gray-400 whitespace-pre-wrap overflow-auto max-h-40 mt-0.5">
              {typeof outcome === 'string' ? outcome : JSON.stringify(outcome, null, 2)}
            </pre>
          </div>
        ))}
      </div>
    )
  }

  return <pre className="text-sm text-gray-300 whitespace-pre-wrap">{JSON.stringify(data, null, 2)}</pre>
}

export default function AgentTrace({ result }) {
  const [open, setOpen] = useState({ situation: true, goals: false, plan: false, execution_results: false })

  if (!result) return null

  return (
    <div className="bg-[#111827] rounded-xl border border-gray-700/30 overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-700/30">
        <p className="text-xs text-gray-400">Agent Reasoning Trace</p>
        {result.replanned && (
          <span className="ml-2 px-1.5 py-0.5 rounded bg-orange-500/20 text-orange-400 text-xs">Replanned</span>
        )}
      </div>
      {STAGES.map(({ key, label, icon, color }) => (
        <div key={key} className="border-b border-gray-700/20 last:border-0">
          <button
            onClick={() => setOpen((o) => ({ ...o, [key]: !o[key] }))}
            className="w-full flex items-center gap-3 px-4 py-3 hover:bg-gray-800/30 transition-colors text-left"
          >
            <span className={`w-7 h-7 rounded-md flex items-center justify-center text-xs font-bold ${color}`}>
              {icon}
            </span>
            <span className="text-sm font-medium text-gray-200 flex-1">{label}</span>
            <span className="text-gray-500 text-xs">{open[key] ? '−' : '+'}</span>
          </button>
          {open[key] && (
            <div className="px-4 pb-4 pt-1">{formatContent(key, result[key])}</div>
          )}
        </div>
      ))}
      {result.reasoning && (
        <div className="px-4 py-3 border-t border-gray-700/30">
          <p className="text-xs text-gray-400 mb-1">Clinical Reasoning</p>
          <p className="text-sm text-gray-300 whitespace-pre-wrap leading-relaxed">{result.reasoning}</p>
        </div>
      )}
    </div>
  )
}
