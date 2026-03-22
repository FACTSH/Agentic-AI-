import { useState, useEffect } from 'react'
import { useParams, Link } from 'react-router-dom'
import { fetchPatientRuns, fetchRun } from '../api'
import PatientBanner from '../components/PatientBanner'
import VitalCard from '../components/VitalCard'
import MortalityGauge from '../components/MortalityGauge'
import ShapBars from '../components/ShapBars'
import CounterfactualCard from '../components/CounterfactualCard'
import LabValues from '../components/LabValues'
import AgentTrace from '../components/AgentTrace'

const VITAL_KEYS = ['HR', 'BP_systolic', 'BP_diastolic', 'SpO2', 'Temperature', 'Respiratory_Rate']

export default function PatientDetail() {
  const { subjectId, hadmId } = useParams()
  const [runs, setRuns] = useState([])
  const [selectedRun, setSelectedRun] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function load() {
      setLoading(true)
      try {
        const runList = await fetchPatientRuns(subjectId, hadmId)
        setRuns(runList)
        if (runList.length > 0) {
          const detail = await fetchRun(runList[0].run_id)
          setSelectedRun(detail)
        }
      } catch (err) {
        console.error('Failed to load patient:', err)
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [subjectId, hadmId])

  const handleRunSelect = async (runId) => {
    try {
      const detail = await fetchRun(runId)
      setSelectedRun(detail)
    } catch (err) {
      console.error('Failed to load run:', err)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 text-gray-500">
        Loading patient data...
      </div>
    )
  }

  if (!selectedRun) {
    return (
      <div className="text-center py-16">
        <p className="text-gray-500 mb-4">No runs found for this patient.</p>
        <Link to="/" className="text-blue-400 hover:underline">Back to Ward</Link>
      </div>
    )
  }

  const { snapshot, result } = selectedRun
  const vitals = snapshot?.vitals || {}
  const labs = snapshot?.labs || {}

  return (
    <div>
      <Link to="/" className="text-sm text-blue-400 hover:underline mb-4 inline-block">&larr; Back to Ward</Link>

      <PatientBanner snapshot={snapshot} result={result} />

      {/* Run selector */}
      {runs.length > 1 && (
        <div className="flex gap-2 mb-4 overflow-x-auto pb-1">
          {runs.map((r) => (
            <button
              key={r.run_id}
              onClick={() => handleRunSelect(r.run_id)}
              className={`px-3 py-1.5 rounded-lg text-xs whitespace-nowrap border transition-colors ${
                selectedRun.run_id === r.run_id
                  ? 'bg-blue-600/20 border-blue-500/40 text-blue-400'
                  : 'bg-[#111827] border-gray-700/30 text-gray-400 hover:border-gray-600'
              }`}
            >
              {new Date(r.timestamp).toLocaleString()} — {r.risk_category || '--'}
            </button>
          ))}
        </div>
      )}

      {/* 3-column layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* LEFT: Vitals + Gauge */}
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            {VITAL_KEYS.map((k) => (
              <VitalCard key={k} vitalKey={k} value={vitals[k]} />
            ))}
          </div>
          <MortalityGauge
            probability={result?.mortality_probability}
            riskCategory={result?.risk_category}
          />
        </div>

        {/* CENTER: SHAP + Counterfactual + Labs */}
        <div className="space-y-4">
          <ShapBars shapTopK={result?.shap_top_k} />
          <CounterfactualCard counterfactual={result?.counterfactual} />
          <LabValues labs={labs} />
        </div>

        {/* RIGHT: Agent Trace */}
        <div>
          <AgentTrace result={result} />
        </div>
      </div>
    </div>
  )
}
