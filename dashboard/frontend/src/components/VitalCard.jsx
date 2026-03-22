const VITAL_META = {
  HR: { label: 'Heart Rate', unit: 'bpm', lo: 60, hi: 100 },
  BP_systolic: { label: 'Systolic BP', unit: 'mmHg', lo: 90, hi: 140 },
  BP_diastolic: { label: 'Diastolic BP', unit: 'mmHg', lo: 60, hi: 90 },
  SpO2: { label: 'SpO2', unit: '%', lo: 95, hi: 100 },
  Temperature: { label: 'Temp', unit: 'F', lo: 97.0, hi: 99.5 },
  Respiratory_Rate: { label: 'Resp Rate', unit: '/min', lo: 12, hi: 20 },
  MAP: { label: 'MAP', unit: 'mmHg', lo: 70, hi: 105 },
}

export default function VitalCard({ vitalKey, value }) {
  const meta = VITAL_META[vitalKey] || { label: vitalKey, unit: '', lo: 0, hi: 999 }
  const v = value != null ? Number(value) : null
  const isAbnormal = v != null && (v < meta.lo || v > meta.hi)

  return (
    <div
      className={`rounded-lg p-3 border ${
        isAbnormal
          ? 'border-red-500/40 bg-red-500/5'
          : 'border-gray-700/30 bg-[#111827]'
      }`}
    >
      <p className="text-xs text-gray-400 mb-1">{meta.label}</p>
      <p className={`text-xl font-bold font-mono ${isAbnormal ? 'text-red-400' : 'text-white'}`}>
        {v != null ? v.toFixed(1) : '--'}
      </p>
      <p className="text-xs text-gray-500">{meta.unit}</p>
    </div>
  )
}
