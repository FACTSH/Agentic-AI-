import { useState, useEffect } from 'react'
import { fetchPatients, fetchStats } from '../api'
import WardStats from '../components/WardStats'
import PatientQueueCard from '../components/PatientQueueCard'

export default function WardOverview() {
  const [patients, setPatients] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)

  const load = async () => {
    try {
      const [p, s] = await Promise.all([fetchPatients(), fetchStats()])
      setPatients(p)
      setStats(s)
    } catch (err) {
      console.error('Failed to load data:', err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    const id = setInterval(load, 10000)
    return () => clearInterval(id)
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 text-gray-500">
        Loading ward data...
      </div>
    )
  }

  return (
    <div>
      <WardStats stats={stats} />
      <PatientQueueCard patients={patients} />
    </div>
  )
}
