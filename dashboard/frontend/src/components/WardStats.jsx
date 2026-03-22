export default function WardStats({ stats }) {
  if (!stats) return null

  const items = [
    { label: 'Patients', value: stats.total_patients, color: 'text-blue-400' },
    { label: 'Total Runs', value: stats.total_runs, color: 'text-purple-400' },
    { label: 'High Risk', value: stats.high_risk_count, color: 'text-red-400' },
    {
      label: 'Avg Mortality',
      value: stats.avg_mortality != null ? `${(stats.avg_mortality * 100).toFixed(1)}%` : '--',
      color: 'text-orange-400',
    },
    { label: 'Fairness Flags', value: stats.fairness_flags, color: 'text-yellow-400' },
  ]

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 mb-6">
      {items.map((item) => (
        <div key={item.label} className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
          <p className="text-xs text-gray-400 mb-1">{item.label}</p>
          <p className={`text-2xl font-bold ${item.color}`}>{item.value}</p>
        </div>
      ))}
    </div>
  )
}
