import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout       from './components/layout/Layout'
import Dashboard    from './pages/Dashboard'
import Comparison   from './pages/Comparison'
import Predict      from './pages/Predict'
import CifarPredict from './pages/CifarPredict'

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/"             element={<Dashboard />}    />
          <Route path="/compare"      element={<Comparison />}   />
          <Route path="/predict"      element={<Predict />}      />
          <Route path="/predict/cifar" element={<CifarPredict />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}
