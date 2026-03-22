const LAB_RANGES = {
  Creatinine: { lo: 0.6, hi: 1.2, unit: 'mg/dL' },
  BUN: { lo: 7, hi: 20, unit: 'mg/dL' },
  Sodium: { lo: 136, hi: 145, unit: 'mEq/L' },
  Potassium: { lo: 3.5, hi: 5.0, unit: 'mEq/L' },
  Glucose: { lo: 70, hi: 100, unit: 'mg/dL' },
  Hemoglobin: { lo: 12, hi: 17, unit: 'g/dL' },
  WBC: { lo: 4.5, hi: 11, unit: 'K/uL' },
  Platelets: { lo: 150, hi: 400, unit: 'K/uL' },
}

export default function LabValues({ labs }) {
  if (!labs || Object.keys(labs).length === 0) {
    return (
      <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
        <p className="text-xs text-gray-400 mb-2">Lab Values</p>
        <p className="text-sm text-gray-500">No lab data available</p>
      </div>
    )
  }

  return (
    <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
      <p className="text-xs text-gray-400 mb-3">Lab Values</p>
      <div className="space-y-1.5">
        {Object.entries(labs).map(([key, value]) => {
          const range = LAB_RANGES[key] || {}
          const v = Number(value)
          const abnormal = range.lo != null && (v < range.lo || v > range.hi)
          return (
            <div key={key} className="flex items-center justify-between text-sm">
              <span className="text-gray-400">{key}</span>
              <div className="flex items-center gap-2">
                <span className={`font-mono ${abnormal ? 'text-red-400 font-semibold' : 'text-white'}`}>
                  {v.toFixed(1)}
                </span>
                <span className="text-xs text-gray-500 w-14">{range.unit || ''}</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
