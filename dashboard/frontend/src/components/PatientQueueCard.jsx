import { Link } from 'react-router-dom'

function riskBadge(category) {
  const map = {
    very_high: { bg: 'bg-red-500/20', text: 'text-red-400', label: 'VERY HIGH' },
    high: { bg: 'bg-orange-500/20', text: 'text-orange-400', label: 'HIGH' },
    moderate: { bg: 'bg-yellow-500/20', text: 'text-yellow-400', label: 'MODERATE' },
    low: { bg: 'bg-green-500/20', text: 'text-green-400', label: 'LOW' },
  }
  const s = map[category] || { bg: 'bg-gray-500/20', text: 'text-gray-400', label: category || '--' }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${s.bg} ${s.text}`}>
      {s.label}
    </span>
  )
}

export default function PatientQueueCard({ patients }) {
  if (!patients || patients.length === 0) {
    return (
      <div className="bg-[#111827] rounded-xl p-8 border border-gray-700/30 text-center text-gray-500">
        No patients yet. Run <code className="text-blue-400">python demo_enhanced.py --pipeline</code> to generate data.
      </div>
    )
  }

  // Sort: very_high > high > moderate > low
  const order = { very_high: 0, high: 1, moderate: 2, low: 3 }
  const sorted = [...patients].sort(
    (a, b) => (order[a.risk_category] ?? 4) - (order[b.risk_category] ?? 4)
  )

  return (
    <div className="bg-[#111827] rounded-xl border border-gray-700/30 overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-700/30">
        <h2 className="text-sm font-semibold text-gray-300">Patient Queue</h2>
      </div>
      <div className="divide-y divide-gray-700/20">
        {sorted.map((p) => (
          <Link
            key={`${p.subject_id}_${p.hadm_id}`}
            to={`/patient/${p.subject_id}/${p.hadm_id}`}
            className="flex items-center justify-between px-4 py-3 hover:bg-gray-800/40 transition-colors"
          >
            <div className="flex items-center gap-4">
              <div className="w-9 h-9 rounded-full bg-blue-600/20 flex items-center justify-center text-sm font-bold text-blue-400">
                {p.gender === 'F' ? 'F' : 'M'}
              </div>
              <div>
                <p className="text-sm font-medium text-white">
                  Patient {p.subject_id}
                  <span className="ml-2 text-xs text-gray-500">ADM {p.hadm_id}</span>
                </p>
                <p className="text-xs text-gray-500">
                  {p.age ? `${p.age}y` : ''} {p.admission_type || ''}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-4">
              {p.vitals && (
                <div className="hidden sm:flex items-center gap-3 text-xs text-gray-400">
                  <span>HR {p.vitals.HR?.toFixed(0) ?? '--'}</span>
                  <span>BP {p.vitals.BP_systolic?.toFixed(0) ?? '--'}/{p.vitals.BP_diastolic?.toFixed(0) ?? '--'}</span>
                  <span>SpO2 {p.vitals.SpO2?.toFixed(0) ?? '--'}%</span>
                </div>
              )}
              <div className="text-right min-w-[80px]">
                {p.mortality_probability != null && (
                  <p className="text-sm font-mono font-semibold text-white mb-0.5">
                    {(p.mortality_probability * 100).toFixed(1)}%
                  </p>
                )}
                {riskBadge(p.risk_category)}
              </div>
            </div>
          </Link>
        ))}
      </div>
    </div>
  )
}
