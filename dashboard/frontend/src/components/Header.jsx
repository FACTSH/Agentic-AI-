import { Link } from 'react-router-dom'

export default function Header() {
  return (
    <header className="bg-[#111827] border-b border-gray-700/50 px-6 py-4">
      <div className="max-w-[1600px] mx-auto flex items-center justify-between">
        <Link to="/" className="flex items-center gap-3 hover:opacity-80">
          <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center text-sm font-bold">
            IC
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white leading-tight">ICU Clinical AI</h1>
            <p className="text-xs text-gray-400">4-Pillar Monitoring Dashboard</p>
          </div>
        </Link>
        <div className="flex items-center gap-4 text-sm text-gray-400">
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></span>
            System Active
          </span>
        </div>
      </div>
    </header>
  )
}
