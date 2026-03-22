const BASE = '/api'

export async function fetchPatients() {
  const res = await fetch(`${BASE}/patients`)
  if (!res.ok) throw new Error('Failed to fetch patients')
  return res.json()
}

export async function fetchPatientRuns(subjectId, hadmId) {
  const res = await fetch(`${BASE}/patients/${subjectId}/${hadmId}/runs`)
  if (!res.ok) throw new Error('Failed to fetch runs')
  return res.json()
}

export async function fetchRun(runId) {
  const res = await fetch(`${BASE}/runs/${runId}`)
  if (!res.ok) throw new Error('Failed to fetch run')
  return res.json()
}

export async function fetchStats() {
  const res = await fetch(`${BASE}/stats`)
  if (!res.ok) throw new Error('Failed to fetch stats')
  return res.json()
}
