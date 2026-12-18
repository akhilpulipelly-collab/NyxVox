
import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  AudioLines,
  BrainCircuit,
  CircleAlert,
  Database,
  FileAudio,
  FileUp,
  Gauge,
  Mic,
  Play,
  ShieldCheck,
  Square,
  UploadCloud,
  Waves
} from 'lucide-react'

const API = 'http://127.0.0.1:8000'

const fmt = n => `${Number(n ?? 0).toFixed(2)}%`

export default function App() {
  const [page, setPage] = useState('overview')
  const [health, setHealth] = useState(null)
  const [training, setTraining] = useState(false)
  const [predicting, setPredicting] = useState(false)
  const [metrics, setMetrics] = useState(null)
  const [result, setResult] = useState(null)
  const [message, setMessage] = useState('')
  const [recording, setRecording] = useState(false)
  const [recordedFile, setRecordedFile] = useState(null)
  const [audioUrl, setAudioUrl] = useState('')

  const recorder = useRef(null)
  const chunks = useRef([])
  const streamRef = useRef(null)

  // Check backend health
  async function refreshHealth() {
    try {
      const response = await fetch(`${API}/api/health`)

      if (!response.ok) {
        throw new Error('Health check failed')
      }

      setHealth(await response.json())
    } catch (err) {
      console.error('Health check error:', err)
      setHealth({ status: 'offline', model_ready: false })
    }
  }

  // Retrieve previously saved training metrics
  async function refreshMetrics() {
    try {
      const response = await fetch(`${API}/api/training-metrics`)

      if (!response.ok) {
        throw new Error('Could not retrieve training metrics')
      }

      const data = await response.json()

      // Backend returns { available: true, metrics: {...} }
      setMetrics(data.available && data.metrics ? data.metrics : null)

    } catch (err) {
      console.error('Metrics loading error:', err)
      setMetrics(null)
    }
  }

  useEffect(() => {
    refreshHealth()
    refreshMetrics()
  }, [])

  // Upload dataset and train model
  async function uploadDataset(e) {
    const file = e.target.files?.[0]
    if (!file) return

    setTraining(true)
    setMessage('Uploading and training model…')
    setResult(null)

    const form = new FormData()
    form.append('file', file)

    try {
      const response = await fetch(`${API}/api/train`, {
        method: 'POST',
        body: form
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Training failed')
      }

      // Training endpoint returns { message, metrics }
      setMetrics(data.metrics ?? null)
      setMessage('Model training completed.')

      await refreshHealth()

    } catch (err) {
      setMessage(err.message)
    } finally {
      setTraining(false)
      e.target.value = ''
    }
  }

  // Analyze uploaded or recorded audio
  async function analyze(file) {
    if (!file) return

    setPredicting(true)
    setMessage('Analyzing audio…')
    setResult(null)

    const form = new FormData()
    form.append('file', file, file.name || 'recording.wav')

    try {
      const response = await fetch(`${API}/api/predict`, {
        method: 'POST',
        body: form
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Analysis failed')
      }

      setResult(data)
      setMessage('Analysis completed.')

    } catch (err) {
      setMessage(err.message)
    } finally {
      setPredicting(false)
    }
  }

  // Start microphone recording
  async function startRecording() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true
      })

      streamRef.current = stream

      const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : ''

      recorder.current = new MediaRecorder(
        stream,
        mime ? { mimeType: mime } : {}
      )

      chunks.current = []

      recorder.current.ondataavailable = e => {
        if (e.data.size) {
          chunks.current.push(e.data)
        }
      }

      recorder.current.onstop = async () => {
        try {
          const blob = new Blob(chunks.current, {
            type: recorder.current.mimeType || 'audio/webm'
          })

          const wav = await convertToWav(blob)

          const file = new File(
            [wav],
            'my-recording.wav',
            { type: 'audio/wav' }
          )

          setRecordedFile(file)

          setAudioUrl(previousUrl => {
            if (previousUrl) URL.revokeObjectURL(previousUrl)
            return URL.createObjectURL(wav)
          })

          setMessage('Recording completed. You can now analyze it.')

        } catch (err) {
          setMessage('Could not process recording: ' + err.message)
        } finally {
          stream.getTracks().forEach(t => t.stop())
          streamRef.current = null
        }
      }

      recorder.current.start()
      setRecording(true)
      setMessage('Recording… speak clearly, then stop.')

    } catch (err) {
      console.error('Microphone error:', err)
      setMessage(
        'Microphone permission was denied or no microphone is available.'
      )
    }
  }

  // Stop microphone recording
  function stopRecording() {
    if (recorder.current && recording) {
      recorder.current.stop()
      setRecording(false)
    }
  }

  // Convert browser recording to WAV
  async function convertToWav(blob) {
    const ctx = new AudioContext()

    try {
      const buffer = await ctx.decodeAudioData(
        await blob.arrayBuffer()
      )

      const channel = buffer.getChannelData(0)
      const samples = new Float32Array(channel.length)

      samples.set(channel)

      const wavBuffer = new ArrayBuffer(44 + samples.length * 2)
      const view = new DataView(wavBuffer)

      const write = (offset, str) => {
        [...str].forEach((c, i) => {
          view.setUint8(offset + i, c.charCodeAt(0))
        })
      }

      write(0, 'RIFF')
      view.setUint32(4, 36 + samples.length * 2, true)
      write(8, 'WAVE')
      write(12, 'fmt ')
      view.setUint32(16, 16, true)
      view.setUint16(20, 1, true)
      view.setUint16(22, 1, true)
      view.setUint32(24, buffer.sampleRate, true)
      view.setUint32(28, buffer.sampleRate * 2, true)
      view.setUint16(32, 2, true)
      view.setUint16(34, 16, true)
      write(36, 'data')
      view.setUint32(40, samples.length * 2, true)

      let offset = 44

      for (let i = 0; i < samples.length; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]))

        view.setInt16(
          offset,
          s < 0 ? s * 0x8000 : s * 0x7fff,
          true
        )
      }

      return new Blob([wavBuffer], { type: 'audio/wav' })

    } finally {
      await ctx.close()
    }
  }

  // Release microphone and audio URL when component unmounts
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }

      if (audioUrl) {
        URL.revokeObjectURL(audioUrl)
      }
    }
  }, [audioUrl])

  const nav = [
    ['overview', 'Overview', Activity],
    ['dataset', 'Upload dataset', Database],
    ['record', 'Record voice', Mic],
    ['analyze', 'Analyze audio', Waves],
    ['results', 'Results', Gauge]
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <AudioLines size={23} />
          </div>

          <div>
            <b>NyxVox</b>
            <small>VOICE FORENSICS</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        {nav.map(([id, label, Icon]) => (
          <button
            key={id}
            className={`nav-item ${page === id ? 'active' : ''}`}
            onClick={() => setPage(id)}
          >
            <Icon size={18} />
            {label}
          </button>
        ))}

        <div className="sidebar-bottom">
          <ShieldCheck size={18} />
          <span>AI-powered audio analysis</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <span className="eyebrow">
              VOICE AUTHENTICITY PLATFORM
            </span>

            <h1>{nav.find(n => n[0] === page)?.[1]}</h1>
          </div>

          <div
            className={`api-status ${
              health?.status === 'ok' ? 'online' : 'offline'
            }`}
          >
            <span />
            API {health?.status === 'ok' ? 'Connected' : 'Disconnected'}
          </div>
        </header>

        {/* OVERVIEW PAGE */}
        {page === 'overview' && (
          <section>
            <div className="hero">
              <div className="hero-copy">
                <span className="pill">
                  <Waves size={14} />
                  REAL-TIME VOICE FORENSICS
                </span>

                <h2>
                  Know the voice.
                  <br />
                  <em>Trust the signal.</em>
                </h2>

                <p>
                  Analyze audio recordings to identify patterns
                  associated with real human speech or AI-generated voices.
                </p>

                <div className="hero-actions">
                  <button
                    className="primary"
                    onClick={() => setPage('analyze')}
                  >
                    Analyze audio <Play size={16} />
                  </button>

                  <button
                    className="secondary"
                    onClick={() => setPage('dataset')}
                  >
                    Train with dataset
                  </button>
                </div>
              </div>

              <div className="hero-art">
                <div className="orb">
                  <AudioLines size={76} />
                </div>

                <div className="orbit orbit-one" />
                <div className="orbit orbit-two" />

                <span className="art-tag tag-a">AUDIO INPUT</span>
                <span className="art-tag tag-b">AI ANALYSIS</span>
              </div>
            </div>

            {/* MODEL STATUS DASHBOARD */}
            <div className="section-heading dashboard-heading">
              <div>
                <span className="eyebrow">SYSTEM OVERVIEW</span>
                <h2>NyxVox at a glance</h2>
              </div>

              <span className="muted">
                Live model and analysis information
              </span>
            </div>

            <div className="dashboard-grid">
              <div className="dashboard-card">
                <div className="dashboard-card-top">
                  <span>API STATUS</span>
                  <Activity size={19} />
                </div>

                <h3 className={health?.status === 'ok' ? 'status-good' : 'status-bad'}>
                  {health?.status === 'ok' ? 'Connected' : 'Disconnected'}
                </h3>

                <p>
                  {health?.status === 'ok'
                    ? 'NyxVox backend is responding.'
                    : 'Unable to reach the backend server.'}
                </p>
              </div>

              <div className="dashboard-card">
                <div className="dashboard-card-top">
                  <span>MODEL STATUS</span>
                  <BrainCircuit size={19} />
                </div>

                <h3 className={health?.model_ready ? 'status-good' : 'status-wait'}>
                  {health?.model_ready ? 'Model ready' : 'Not trained'}
                </h3>

                <p>
                  {health?.model_ready
                    ? 'Ready to analyze audio recordings.'
                    : 'Upload a labelled dataset to train the model.'}
                </p>
              </div>

              <div className="dashboard-card">
                <div className="dashboard-card-top">
                  <span>TRAINING SAMPLES</span>
                  <Database size={19} />
                </div>

                <h3>
                  {metrics?.samples != null
                    ? Number(metrics.samples).toLocaleString()
                    : '—'}
                </h3>

                <p>
                  {metrics
                    ? `${Number(metrics.train_samples ?? 0).toLocaleString()} training · ${Number(metrics.test_samples ?? 0).toLocaleString()} testing`
                    : 'Train a dataset to view sample information.'}
                </p>
              </div>

              <div className="dashboard-card">
                <div className="dashboard-card-top">
                  <span>LATEST PREDICTION</span>
                  <AudioLines size={19} />
                </div>

                <h3 className={
                  result
                    ? result.prediction === 'FAKE'
                      ? 'status-bad'
                      : 'status-good'
                    : ''
                }>
                  {result ? result.prediction : 'No analysis'}
                </h3>

                <p>
                  {result
                    ? `Confidence: ${fmt(result.confidence)}`
                    : 'Analyze audio to see the latest result.'}
                </p>
              </div>
            </div>

            {/* MODEL PERFORMANCE */}
            <div className="dashboard-performance">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">MODEL EVALUATION</span>
                  <h2>Training performance</h2>
                </div>

                <span className="muted">
                  {metrics ? 'Latest training run' : 'Awaiting training'}
                </span>
              </div>

              {metrics ? (
                <>
                  <div className="metric-grid">
                    {[
                      ['Accuracy', metrics.accuracy],
                      ['Precision', metrics.precision],
                      ['Recall', metrics.recall],
                      ['F1 score', metrics.f1]
                    ].map(([label, value]) => (
                      <div className="metric" key={label}>
                        <span>{label}</span>
                        <b>{fmt(value)}</b>
                      </div>
                    ))}
                  </div>

                  <p className="fine-print">
                    These metrics describe the evaluation split used during
                    training. They do not guarantee performance on unseen,
                    real-world recordings.
                  </p>
                </>
              ) : (
                <div className="dashboard-empty">
                  <Database size={25} />
                  <h3>No training evaluation available</h3>
                  <p>
                    Upload a dataset and train NyxVox to display its
                    evaluation metrics here.
                  </p>
                  <button
                    className="primary"
                    onClick={() => setPage('dataset')}
                  >
                    Train model
                  </button>
                </div>
              )}
            </div>

            {/* LATEST PREDICTION */}
            {result && (
              <div className="dashboard-latest">
                <div className="section-heading">
                  <div>
                    <span className="eyebrow">LATEST AUDIO ANALYSIS</span>
                    <h2>Most recent prediction</h2>
                  </div>

                  <button
                    className="secondary"
                    onClick={() => setPage('results')}
                  >
                    View results
                  </button>
                </div>

                <Result result={result} />
              </div>
            )}

            <div className="section-heading">
              <div>
                <span className="eyebrow">GET STARTED</span>
                <h2>Choose your workflow</h2>
              </div>

              <span className="muted">
                Three ways to explore NyxVox
              </span>
            </div>

            <div className="feature-grid">
              <Feature
                icon={<Database />}
                number="01"
                title="Upload a dataset"
                desc="Train a baseline detector using labelled real and fake audio folders."
                action="Upload dataset"
                onClick={() => setPage('dataset')}
              />

              <Feature
                icon={<Mic />}
                number="02"
                title="Record your voice"
                desc="Record a sample directly from your microphone and analyze it."
                action="Open recorder"
                onClick={() => setPage('record')}
              />

              <Feature
                icon={<FileAudio />}
                number="03"
                title="Analyze audio"
                desc="Submit an audio file and view the model's prediction and confidence."
                action="Analyze audio"
                onClick={() => setPage('analyze')}
              />
            </div>

            <div className="notice">
              <CircleAlert size={18} />

              <div>
                <b>Research prototype</b>
                <p>
                  Predictions are experimental and should not be used as
                  proof of identity or for high-stakes decisions.
                </p>
              </div>
            </div>
          </section>
        )}

        {/* DATASET UPLOAD PAGE */}
        {page === 'dataset' && (
          <section className="content-panel">
            <PanelTitle
              eyebrow="MODEL TRAINING"
              title="Upload your labelled dataset"
              desc="Provide real and AI-generated audio examples so NyxVox can train a baseline classifier."
            />

            <div className="dataset-layout">
              <div className="upload-card">
                <div className="upload-icon">
                  <UploadCloud size={28} />
                </div>

                <h3>Upload dataset ZIP</h3>

                <p>
                  Choose a ZIP file containing two folders named
                  <code> real </code>
                  and
                  <code> fake</code>.
                </p>

                <label className="file-button">
                  {training ? 'Training model…' : 'Choose ZIP dataset'}

                  <input
                    type="file"
                    accept=".zip"
                    onChange={uploadDataset}
                    disabled={training}
                  />
                </label>

                <small>Supported audio: WAV, FLAC and OGG</small>
              </div>

              <div className="format-card">
                <h3>Required folder structure</h3>

                <pre>{`my_dataset.zip
├── real/
│   ├── human_001.wav
│   └── human_002.wav
└── fake/
    ├── ai_001.wav
    └── ai_002.wav`}</pre>

                <p>
                  Use at least two readable audio files in each class.
                  More diverse examples generally produce more useful
                  evaluation.
                </p>
              </div>
            </div>

            {message && <div className="message">{message}</div>}

            {metrics && <Metrics metrics={metrics} />}
          </section>
        )}

        {/* RECORD VOICE PAGE */}
        {page === 'record' && (
          <section className="content-panel">
            <PanelTitle
              eyebrow="MICROPHONE INPUT"
              title="Record a voice sample"
              desc="Record a short sample, then send it to the trained model for analysis."
            />

            <div className="recorder-card">
              <div className={`mic-orb ${recording ? 'is-recording' : ''}`}>
                <Mic size={38} />
              </div>

              <div className="record-state">
                {recording
                  ? 'Recording in progress'
                  : 'Ready to record'}
              </div>

              <p className="muted">
                Allow microphone access when your browser asks.
              </p>

              <div className="record-actions">
                {!recording ? (
                  <button
                    className="primary"
                    onClick={startRecording}
                  >
                    <Mic size={17} />
                    Start recording
                  </button>
                ) : (
                  <button
                    className="danger"
                    onClick={stopRecording}
                  >
                    <Square size={16} />
                    Stop recording
                  </button>
                )}
              </div>

              {audioUrl && (
                <div className="audio-preview">
                  <audio controls src={audioUrl} />

                  <button
                    className="primary"
                    disabled={predicting || !health?.model_ready || !recordedFile}
                    onClick={() => analyze(recordedFile)}
                  >
                    {predicting ? 'Analyzing…' : 'Analyze recording'}
                  </button>
                </div>
              )}
            </div>

            <div className="notice">
              <CircleAlert size={18} />

              <div>
                <b>For fair testing</b>

                <p>
                  Record a human voice here. To test an AI voice,
                  upload a separately generated synthetic audio file
                  in Analyze Audio. Keep labels correct when building
                  a training dataset.
                </p>
              </div>
            </div>

            {message && <div className="message">{message}</div>}

            {result && <Result result={result} />}
          </section>
        )}

        {/* ANALYZE AUDIO PAGE */}
        {page === 'analyze' && (
          <section className="content-panel">
            <PanelTitle
              eyebrow="AUDIO CLASSIFICATION"
              title="Analyze an audio file"
              desc="Upload a supported audio file to receive a real/fake prediction from your trained model."
            />

            <div className="upload-card wide">
              <div className="upload-icon">
                <FileUp size={28} />
              </div>

              <h3>Select audio recording</h3>

              <p>
                Upload WAV, FLAC or OGG audio. A trained model is required.
              </p>

              <label className="file-button">
                Choose audio file

                <input
                  type="file"
                  accept=".wav,.flac,.ogg,audio/wav,audio/flac,audio/ogg"
                  onChange={e => analyze(e.target.files?.[0])}
                  disabled={predicting || !health?.model_ready}
                />
              </label>

              <small>
                {health?.model_ready
                  ? 'Model ready for predictions'
                  : 'No trained model found — upload a dataset first'}
              </small>
            </div>

            {message && <div className="message">{message}</div>}

            {predicting && (
              <div className="loading">
                <div className="spinner" />
                Analyzing audio features…
              </div>
            )}

            {result && <Result result={result} />}
          </section>
        )}

        {/* RESULTS PAGE */}
        {page === 'results' && (
          <section className="content-panel">
            <PanelTitle
              eyebrow="ANALYSIS SUMMARY"
              title="Your latest result"
              desc="Review the most recent prediction and model evaluation metrics."
            />

            {result ? (
              <Result result={result} />
            ) : (
              <div className="empty">
                <Gauge size={34} />

                <h3>No audio analysis yet</h3>

                <p>
                  Analyze a recording to see its prediction here.
                </p>

                <button
                  className="primary"
                  onClick={() => setPage('analyze')}
                >
                  Analyze audio
                </button>
              </div>
            )}

            {metrics && <Metrics metrics={metrics} />}
          </section>
        )}

        <footer>
          NYXVOX <span>·</span> Experimental AI voice forensics prototype
        </footer>
      </main>
    </div>
  )
}


// FEATURE CARD
function Feature({ icon, number, title, desc, action, onClick }) {
  return (
    <article className="feature-card">
      <div className="feature-top">
        <div className="feature-icon">{icon}</div>
        <span>{number}</span>
      </div>

      <h3>{title}</h3>

      <p>{desc}</p>

      <button onClick={onClick}>
        {action} <span>↗</span>
      </button>
    </article>
  )
}


// PANEL TITLE
function PanelTitle({ eyebrow, title, desc }) {
  return (
    <div className="panel-title">
      <span className="eyebrow">{eyebrow}</span>
      <h2>{title}</h2>
      <p>{desc}</p>
    </div>
  )
}


// PREDICTION RESULT
function Result({ result }) {
  const fake = result.prediction === 'FAKE'

  return (
    <div className="result-card">
      <div className="result-head">
        <div>
          <span className="eyebrow">MODEL PREDICTION</span>

          <h3>
            {fake ? 'AI-generated voice' : 'Real human voice'}
          </h3>
        </div>

        <span className={`prediction ${fake ? 'fake' : 'real'}`}>
          {result.prediction}
        </span>
      </div>

      <div className="confidence">
        <div>
          <span>Model confidence</span>
          <b>{fmt(result.confidence)}</b>
        </div>

        <div className="progress">
          <i style={{ width: `${result.confidence}%` }} />
        </div>
      </div>

      <div className="prob-grid">
        {Object.entries(result.probabilities || {}).map(([k, v]) => (
          <div key={k}>
            <span>{k.toUpperCase()}</span>
            <b>{fmt(v)}</b>
          </div>
        ))}
      </div>

      <p className="fine-print">{result.warning}</p>
    </div>
  )
}


// MODEL EVALUATION METRICS
function Metrics({ metrics: m }) {
  if (!m) return null

  return (
    <div className="metrics-wrap">
      <div className="section-heading">
        <div>
          <span className="eyebrow">TRAINING EVALUATION</span>
          <h2>Model evaluation</h2>
        </div>
      </div>

      <div className="metric-grid">
        {[
          ['Accuracy', m.accuracy],
          ['Precision', m.precision],
          ['Recall', m.recall],
          ['F1 score', m.f1]
        ].map(([k, v]) => (
          <div className="metric" key={k}>
            <span>{k}</span>
            <b>{fmt(v)}</b>
          </div>
        ))}
      </div>

      <div className="cm-card">
        <h3>Confusion matrix</h3>

        <p className="muted">
          Rows = actual class · Columns = predicted class
        </p>

        <div className="matrix">
          <span></span>
          <b>Predicted real</b>
          <b>Predicted fake</b>

          <b>Actual real</b>
          <strong>{m.confusion_matrix?.[0]?.[0] ?? 0}</strong>
          <strong>{m.confusion_matrix?.[0]?.[1] ?? 0}</strong>

          <b>Actual fake</b>
          <strong>{m.confusion_matrix?.[1]?.[0] ?? 0}</strong>
          <strong>{m.confusion_matrix?.[1]?.[1] ?? 0}</strong>
        </div>

        <p className="fine-print">{m.note}</p>

        <p className="muted">
          Samples: {Number(m.samples ?? 0).toLocaleString()} total ·
          {' '}{Number(m.train_samples ?? 0).toLocaleString()} training ·
          {' '}{Number(m.test_samples ?? 0).toLocaleString()} testing
        </p>
      </div>
    </div>
  )
}
