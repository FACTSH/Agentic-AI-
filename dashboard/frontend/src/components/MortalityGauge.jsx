export default function MortalityGauge({ probability, riskCategory }) {
  const pct = probability != null ? probability : 0
  const angle = pct * 180 // 0-180 degrees for a half-arc

  // Arc parameters
  const cx = 100, cy = 100, r = 80
  const startAngle = Math.PI
  const endAngle = Math.PI + (angle * Math.PI) / 180

  const x1 = cx + r * Math.cos(startAngle)
  const y1 = cy + r * Math.sin(startAngle)
  const x2 = cx + r * Math.cos(endAngle)
  const y2 = cy + r * Math.sin(endAngle)
  const largeArc = angle > 90 ? 1 : 0

  const colors = {
    very_high: '#ef4444',
    high: '#f97316',
    moderate: '#eab308',
    low: '#22c55e',
  }
  const color = colors[riskCategory] || '#6b7280'

  return (
    <div className="bg-[#111827] rounded-xl p-4 border border-gray-700/30">
      <p className="text-xs text-gray-400 mb-2">Mortality Risk</p>
      <div className="flex justify-center">
        <svg viewBox="0 0 200 120" className="w-full max-w-[220px]">
          {/* Background arc */}
          <path
            d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
            fill="none"
            stroke="#1f2937"
            strokeWidth="12"
            strokeLinecap="round"
          />
          {/* Value arc */}
          {probability != null && (
            <path
              d={`M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`}
              fill="none"
              stroke={color}
              strokeWidth="12"
              strokeLinecap="round"
            />
          )}
          {/* Center text */}
          <text x={cx} y={cy - 8} textAnchor="middle" className="text-3xl font-bold" fill="white" fontSize="28">
            {probability != null ? `${(pct * 100).toFixed(1)}%` : '--'}
          </text>
          <text x={cx} y={cy + 14} textAnchor="middle" fill={color} fontSize="12" fontWeight="600">
            {riskCategory?.replace('_', ' ').toUpperCase() || ''}
          </text>
        </svg>
      </div>
    </div>
  )
}
