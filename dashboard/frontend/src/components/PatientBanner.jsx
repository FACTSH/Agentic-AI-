export default function PatientBanner({ snapshot, result }) {
  if (!snapshot) return null
  const risk = result?.risk_category
  const riskColors = {
    very_high: 'border-red-500/50 bg-red-500/5',
    high: 'border-orange-500/50 bg-orange-500/5',
    moderate: 'border-yellow-500/50 bg-yellow-500/5',
    low: 'border-green-500/50 bg-green-500/5',
  }

  return (
    <div className={`rounded-xl p-4 border ${riskColors[risk] || 'border-gray-700/30 bg-[#111827]'} mb-6`}>
      <div className="flex items-center justify-between flex-wrap gap-4">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-full bg-blue-600/20 flex items-center justify-center text-lg font-bold text-blue-400">
            {snapshot.gender === 'F' ? 'F' : 'M'}
          </div>
          <div>
            <h2 className="text-xl font-bold text-white">Patient {snapshot.subject_id}</h2>
            <p className="text-sm text-gray-400">
              ADM {snapshot.hadm_id} &middot; {snapshot.age}y {snapshot.gender} &middot; {snapshot.admission_type}
              {snapshot.insurance && <span> &middot; {snapshot.insurance}</span>}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-6 text-sm">
          {snapshot.comorbidities && snapshot.comorbidities.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {snapshot.comorbidities.filter(c => c !== 'None').map((c) => (
                <span key={c} className="px-2 py-0.5 rounded bg-gray-700/40 text-xs text-gray-300">{c}</span>
              ))}
            </div>
          )}
          {result?.fairness_flag && (
            <span className="px-2 py-0.5 rounded bg-yellow-500/20 text-yellow-400 text-xs font-medium">
              Fairness Flag
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
