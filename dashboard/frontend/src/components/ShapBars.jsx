export default function ShapBars({ shapTopK }) {
  if (!shapTopK || shapTopK.length === 0) {
    return (
      <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
        <p className="text-xs text-gray-400 mb-2">SHAP Feature Importance</p>
        <p className="text-sm text-gray-500">No SHAP data available</p>
      </div>
    )
  }

  const maxVal = Math.max(...shapTopK.map(([, v]) => Math.abs(v)), 0.001)

  return (
    <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
      <p className="text-xs text-gray-400 mb-3">SHAP Feature Importance</p>
      <div className="space-y-2">
        {shapTopK.slice(0, 8).map(([name, value, direction], i) => {
          const absVal = Math.abs(value)
          const widthPct = (absVal / maxVal) * 100
          const isRisk = direction === 'increases_risk' || value > 0
          return (
            <div key={i} className="flex items-center gap-2">
              <span className="text-xs text-gray-400 w-28 truncate text-right shrink-0">{name}</span>
              <div className="flex-1 h-5 bg-gray-800 rounded overflow-hidden relative">
                <div
                  className={`h-full rounded ${isRisk ? 'bg-red-500/70' : 'bg-green-500/70'}`}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
              <span className={`text-xs font-mono w-16 text-right ${isRisk ? 'text-red-400' : 'text-green-400'}`}>
                {value >= 0 ? '+' : ''}{value.toFixed(4)}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}
