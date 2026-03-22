import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Header from './components/Header'
import WardOverview from './pages/WardOverview'
import PatientDetail from './pages/PatientDetail'

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-[#0a0e1a]">
        <Header />
        <main className="max-w-[1600px] mx-auto px-4 py-6">
          <Routes>
            <Route path="/" element={<WardOverview />} />
            <Route path="/patient/:subjectId/:hadmId" element={<PatientDetail />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
