import React, { useEffect, useState } from 'react'
import axios from 'axios'
import Modal from 'react-modal'

Modal.setAppElement('#root')

type Candidate = {
  tic_id: string,
  status: string,
  last_processed?: string,
  candidate_id?: number,
  period?: number,
  duration?: number,
  depth?: number,
  snr?: number,
  sde?: number,
  prediction_id?: number,
  model_version?: string,
  confidence?: number,
  predicted_class?: string,
  fp_score?: number,
  cp_score?: number,
  prediction_timestamp?: string
}

export default function App(){
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<Candidate | null>(null)

  useEffect(()=>{
    axios.get('/api/candidates')
      .then(res=>{
        setCandidates(res.data.data || [])
      })
      .catch(err=>console.error(err))
      .finally(()=>setLoading(false))
  }, [])

  return (
    <div className="app-root">
      <header>
        <h1>Candidatos a Exoplanetas — Hyperion</h1>
      </header>

      <div className="nav-buttons">
        <button>Coletar Dados</button>
        <button>Ver Dados</button>
        <button>NASA API</button>
      </div>

      {loading ? <div className="loading">Carregando...</div> : (
        <table className="candidates-table">
          <thead>
            <tr>
              <th></th>
              <th>TIC</th>
              <th>Status</th>
              <th>Período (dias)</th>
              <th>Raio Plan. (Re)</th>
              <th>Temp. Eq. (K)</th>
            </tr>
          </thead>
          <tbody>
            {candidates.map((c, idx)=> (
              <tr key={idx} onClick={()=>setSelected(c)}>
                <td><div className="mini-planet-globe" style={{background: 'linear-gradient(135deg,#2b6fd6,#88e0ff)'}}></div></td>
                <td>{c.tic_id}</td>
                <td>{c.status}</td>
                <td>{c.period ?? '—'}</td>
                <td>{c.depth ?? '—'}</td>
                <td>{c.snr ?? '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <Modal isOpen={!!selected} onRequestClose={()=>setSelected(null)} contentLabel="Detalhes">
        {selected && (
          <div className="modal-inner">
            <button className="close" onClick={()=>setSelected(null)}>×</button>
            <div className="globe-placeholder" />
            <div className="info-list">
              <h3>TIC {selected.tic_id}</h3>
              <p><strong>Status:</strong> {selected.status}</p>
              <p><strong>Período:</strong> {selected.period ?? '—'}</p>
              <p><strong>Duração:</strong> {selected.duration ?? '—'}</p>
              <p><strong>SNR:</strong> {selected.snr ?? '—'}</p>
              <p><strong>Confiança (ML):</strong> {selected.confidence ?? '—'}</p>
              <p><strong>Classificação:</strong> {selected.predicted_class ?? '—'}</p>
            </div>
          </div>
        )}
      </Modal>

    </div>
  )
}
