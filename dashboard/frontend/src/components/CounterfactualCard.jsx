export default function CounterfactualCard({ counterfactual }) {
  if (!counterfactual || !counterfactual.counterfactual_found) {
    return (
      <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
        <p className="text-xs text-gray-400 mb-2">Counterfactual Explanation</p>
        <p className="text-sm text-gray-500">No counterfactual available</p>
      </div>
    )
  }

  return (
    <div className="bg-[#111827] rounded-xl p-4 border border-blue-500/20">
      <p className="text-xs text-gray-400 mb-2">Counterfactual Explanation</p>
      <p className="text-sm text-blue-300 leading-relaxed">{counterfactual.narrative}</p>
      {counterfactual.changes && (
        <div className="mt-3 space-y-1">
          {Object.entries(counterfactual.changes).map(([key, val]) => (
            <div key={key} className="flex justify-between text-xs">
              <span className="text-gray-400">{key}</span>
              <span className="text-blue-400 font-mono">
                {typeof val === 'number' ? val.toFixed(2) : String(val)}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
