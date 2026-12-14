'use client'

import { useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, BarChart3, Building2, CalendarDays,
  Check, CircleHelp, CloudSun, Database, FileSpreadsheet, Gauge,
  Layers3, LoaderCircle, Menu, MoreHorizontal, Sparkles, Upload, Users,
  X,
} from 'lucide-react'
import {
  addBoostedModelAdapters, analyzeEnergyRows, createDemoRows, parseEnergyCsv,
  type EnergyRow, type ForecastPoint, type ForecastResult,
} from '@/lib/forecasting'

type Section = 'Overview' | 'Data & uploads' | 'Model analysis' | 'Forecast' | 'Reports'

const NAV_ITEMS: { label: Section; icon: typeof Activity }[] = [
  { label: 'Overview', icon: Gauge },
  { label: 'Data & uploads', icon: Database },
  { label: 'Model analysis', icon: Layers3 },
  { label: 'Forecast', icon: Activity },
  { label: 'Reports', icon: FileSpreadsheet },
]

const EMPTY_RESULT: ForecastResult = {
  history: [],
  forecast: [],
  metrics: [],
  selectedModel: '',
  occupancyCoverage: 0,
  rowCount: 0,
  missingWeather: 0,
  dateRange: 'Upload a dataset to begin',
}

const number = (value: number, digits = 1) => value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
const timeLabel = (value: string) => new Date(value).toLocaleTimeString([], { hour: 'numeric', hour12: true })
const dateLabel = (value: string) => new Date(value).toLocaleDateString([], { month: 'short', day: 'numeric' })

function LineChart({ points, showActual = true, compact = false }: { points: ForecastPoint[]; showActual?: boolean; compact?: boolean }) {
  const width = 900
  const height = compact ? 208 : 250
  const left = 42
  const right = 12
  const top = 12
  const bottom = 28
  const values = points.flatMap((point) => [point.predicted, ...(point.actual === undefined ? [] : [point.actual])])
  const min = Math.min(...values) * 0.88
  const max = Math.max(...values) * 1.08
  const x = (index: number) => left + (index / Math.max(1, points.length - 1)) * (width - left - right)
  const y = (value: number) => top + (1 - (value - min) / Math.max(1, max - min)) * (height - top - bottom)
  const predictedPath = points.map((point, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(point.predicted).toFixed(1)}`).join(' ')
  const actualPoints = points.filter((point) => point.actual !== undefined)
  const actualPath = actualPoints.map((point, i) => {
    const originalIndex = points.indexOf(point)
    return `${i ? 'L' : 'M'}${x(originalIndex).toFixed(1)},${y(point.actual as number).toFixed(1)}`
  }).join(' ')
  const gridValues = Array.from({ length: 4 }, (_, index) => min + ((max - min) * index) / 3)
  const labelIndices = [0, Math.floor((points.length - 1) / 3), Math.floor(((points.length - 1) * 2) / 3), points.length - 1]
  return (
    <div className="chart-frame" role="img" aria-label={showActual ? 'Line chart comparing actual and predicted energy use over time' : 'Line chart showing the next 24 hours of predicted energy use'}>
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className="energy-chart" aria-hidden="true">
        {gridValues.map((value, index) => <g key={index}><line x1={left} x2={width - right} y1={y(value)} y2={y(value)} className="chart-grid" /><text x={left - 8} y={y(value) + 4} textAnchor="end" className="chart-axis">{Math.round(value)}</text></g>)}
        {showActual && actualPoints.length > 0 && <path d={actualPath} className="chart-line chart-line-actual" />}
        <path d={predictedPath} className="chart-line chart-line-predicted" />
        {labelIndices.map((index) => <text key={index} x={x(index)} y={height - 5} textAnchor={index === 0 ? 'start' : index === points.length - 1 ? 'end' : 'middle'} className="chart-axis">{timeLabel(points[index].timestamp)}</text>)}
      </svg>
    </div>
  )
}

function MetricCard({ label, value, detail, icon: Icon }: { label: string; value: string; detail: string; icon: typeof Activity }) {
  return <article className="metric-card"><div className="metric-top"><span>{label}</span><Icon size={17} strokeWidth={1.7} /></div><strong>{value}</strong><p>{detail}</p></article>
}

export function EnergyDashboard() {
  const fileInput = useRef<HTMLInputElement>(null)
  const [rows, setRows] = useState<EnergyRow[]>([])
  const [fileName, setFileName] = useState('')
  const [active, setActive] = useState<Section>('Data & uploads')
  const [notice, setNotice] = useState('')
  const [saving, setSaving] = useState(false)
  const [trainingModels, setTrainingModels] = useState(false)
  const [boostedModelsReady, setBoostedModelsReady] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [mobileNav, setMobileNav] = useState(false)
  const [result, setResult] = useState<ForecastResult>(EMPTY_RESULT)
  const [sourceKind, setSourceKind] = useState<'none' | 'demo' | 'upload'>('none')

  const bestModel = result.metrics[0] ?? { name: '—', mae: 0, rmse: 0, wape: null }
  const averageEnergy = useMemo(() => rows.reduce((sum, row) => sum + row.energy, 0) / Math.max(rows.length, 1), [rows])
  const averageOccupancy = useMemo(() => {
    const observed = rows.filter((row) => row.wifi !== null)
    return observed.length ? observed.reduce((sum, row) => sum + (row.wifi ?? 0), 0) / observed.length : 0
  }, [rows])
  const occupancyProfile = useMemo(() => {
    const buckets = Array.from({ length: 12 }, (_, index) => {
      const hour = index * 2
      const bucketRows = rows.filter((row) => Math.floor(new Date(row.timestamp).getHours() / 2) === index)
      const values = bucketRows.map((row) => {
        if (row.wifi !== null) return row.wifi
        const date = new Date(row.timestamp)
        const businessHour = hour >= 8 && hour < 18 && date.getDay() > 0 && date.getDay() < 6
        return Math.max(1, averageOccupancy * (businessHour ? 2.2 : 0.45))
      })
      return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0
    })
    const maximum = Math.max(1, ...buckets)
    return buckets.map((value) => Math.round(12 + (value / maximum) * 42))
  }, [rows, averageOccupancy])
  const peakForecast = Math.max(0, ...result.forecast.map((point) => point.predicted))

  async function acceptFile(file?: File) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.csv')) { setNotice('Please choose a CSV file.'); return }
    if (file.size > 20 * 1024 * 1024) { setNotice('This file is larger than the 20 MB upload limit.'); return }
    try {
      const parsed = parseEnergyCsv(await file.text())
      let analyzed = analyzeEnergyRows(parsed)
      setRows(parsed)
      setResult(analyzed)
      setFileName(file.name.slice(0, 120))
      setSourceKind('upload')
      setBoostedModelsReady(false)
      setActive('Overview')
      setSaving(true)
      setTrainingModels(true)
      setNotice(`Processed ${parsed.length.toLocaleString()} valid hourly rows. Training XGBoost and LightGBM on the latest 80%…`)
      try {
        analyzed = await addBoostedModelAdapters(parsed, analyzed)
        setResult(analyzed)
        setBoostedModelsReady(true)
        setNotice('XGBoost and LightGBM evaluated on the chronological holdout.')
      } catch (error) {
        setNotice(error instanceof Error ? `${error.message} The local baseline forecast is still available.` : 'Boosted models could not run. The local baseline forecast is still available.')
      } finally {
        setTrainingModels(false)
        setSaving(false)
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'The CSV could not be processed.')
    }
  }

  async function loadDemo() {
    const sample = createDemoRows()
    const baseline = analyzeEnergyRows(sample)
    setRows(sample)
    setResult(baseline)
    setFileName('campus-energy-march.csv')
    setSourceKind('demo')
    setBoostedModelsReady(false)
    setActive('Overview')
    setTrainingModels(true)
    setNotice('Demo data loaded. Training XGBoost and LightGBM…')
    try {
      const analyzed = await addBoostedModelAdapters(sample, baseline)
      setResult(analyzed)
      setBoostedModelsReady(true)
      setNotice('XGBoost and LightGBM evaluated on the demo dataset.')
    } catch (error) {
      setNotice(error instanceof Error ? `${error.message} Local baseline models are still available.` : 'Boosted models could not run. Local baseline models are still available.')
    } finally {
      setTrainingModels(false)
    }
  }

  async function trainBoostedModels() {
    setTrainingModels(true)
    setNotice('Training XGBoost and LightGBM on the current dataset…')
    try {
      const analyzed = await addBoostedModelAdapters(rows, analyzeEnergyRows(rows))
      setResult(analyzed)
      setBoostedModelsReady(true)
      setNotice('XGBoost and LightGBM evaluated on the chronological holdout.')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Boosted models could not run.')
    } finally {
      setTrainingModels(false)
    }
  }


  function downloadReport() {
    const lines = [
      'record_type,timestamp,actual_kwh,predicted_kwh,occupancy_estimate_percent,model,mae_kwh,rmse_kwh,wape_percent',
      ...result.history.map((point) => `actual,${point.timestamp},${point.actual?.toFixed(3) ?? ''},${point.predicted.toFixed(3)},${point.occupancy.toFixed(1)},,,,`),
      ...result.forecast.map((point) => `forecast,${point.timestamp},,${point.predicted.toFixed(3)},${point.occupancy.toFixed(1)},,,,`),
      ...result.metrics.map((metric) => `model_metric,,,,,${metric.name},${metric.mae.toFixed(3)},${metric.rmse.toFixed(3)},${metric.wape?.toFixed(2) ?? ''}`),
    ]
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `energypredict-report-${new Date().toISOString().slice(0, 10)}.csv`
    anchor.click()
    URL.revokeObjectURL(url)
  }

  function downloadTemplate() {
    const template = 'timestamp,energy_kwh,temperature_c,wifi_connections\n2025-03-01T00:00:00Z,42.5,12.4,5\n'
    const url = URL.createObjectURL(new Blob([template], { type: 'text/csv;charset=utf-8' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'energypredict-template.csv'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  function navigate(section: Section) {
    if (sourceKind === 'none' && section !== 'Data & uploads') {
      setActive('Data & uploads')
      setNotice('Upload your own CSV or load the demo dataset to view dashboard results.')
    } else {
      setActive(section)
    }
    setMobileNav(false)
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
        <a className="brand" href="#overview" onClick={(event) => { event.preventDefault(); navigate('Overview') }}>
          <span className="brand-mark"><Building2 size={19} strokeWidth={2} /></span><span>Energy<span className="brand-light">Predict</span></span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <div className="building-picker"><span className="building-avatar">N</span><span className="building-name"><strong>North Campus</strong><small>Building portfolio</small></span></div>
        <div className="nav-label">ANALYTICS</div>
        <nav className="side-nav" aria-label="Main navigation">
          {NAV_ITEMS.map(({ label, icon: Icon }) => <button key={label} type="button" onClick={() => navigate(label)} className={`nav-item ${active === label ? 'nav-active' : ''}`} disabled={sourceKind === 'none' && label !== 'Data & uploads'} aria-current={active === label ? 'page' : undefined}><Icon size={18} strokeWidth={1.7} /><span>{label}</span>{label === 'Data & uploads' && <span className="nav-count">{sourceKind === 'none' ? '0' : '1'}</span>}</button>)}
        </nav>
        <div className="sidebar-spacer" />
        <section className="sidebar-status"><div className="status-dot" /><span>Forecast engine ready</span><small>Occupancy features enabled</small></section>
        <button type="button" className="help-link" onClick={() => navigate('Data & uploads')}><CircleHelp size={16} /> Data guide <ArrowRight size={14} /></button>
        <div className="profile-row"><span className="profile-avatar">EP</span><span className="profile-text"><strong>EnergyPredict</strong><small>MVP workspace</small></span><MoreHorizontal size={19} /></div>
      </aside>
      {mobileNav && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMobileNav(false)} />}
      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><button className="mobile-menu" type="button" aria-label="Open navigation" onClick={() => setMobileNav(true)}><Menu size={20} /></button><span>Energy analytics</span><span className="breadcrumb-sep">/</span><strong>{active}</strong></div>
          <div className="topbar-actions"><div className="live-status"><span /> Model workspace</div><span className="top-avatar" aria-label="EnergyPredict workspace">EP</span></div>
        </header>
        <div className="content-wrap">
          {notice && <div className="notice" role="status"><span>{saving && <LoaderCircle className="save-spinner" size={14} />}{notice}</span><button type="button" onClick={() => setNotice('')} aria-label="Dismiss message"><X size={15} /></button></div>}
          {active === 'Overview' && <>
            <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-dot" /> BUILDING INTELLIGENCE</div><h1>Energy overview</h1><p>Forecast consumption with occupancy in the loop.</p></div><div className="heading-actions"><button className="button button-secondary" onClick={downloadReport}><ArrowDownToLine size={16} /> Export report</button><button className="button button-primary" onClick={() => navigate('Data & uploads')}><Upload size={16} /> Upload data</button></div></div>
            <div className="overview-toolbar"><span className="range-label"><CalendarDays size={15} /> {result.dateRange}</span><span className={`source-pill ${sourceKind === 'upload' ? 'source-upload' : ''}`}><span />{sourceKind === 'upload' ? 'Your dataset' : sourceKind === 'demo' ? 'Interactive demo data' : 'No dataset loaded'}</span></div>
            <section className="metric-grid" aria-label="Key metrics">
              <MetricCard label="Average hourly use" value={`${number(averageEnergy)} kWh`} detail="Across all valid readings" icon={Activity} />
              <MetricCard label="Forecast horizon" value="24 hours" detail={`${number(peakForecast)} kWh peak expected`} icon={CalendarDays} />
              <MetricCard label="Estimated occupancy" value={averageOccupancy ? `${Math.round(averageOccupancy)} devices` : `${Math.round(result.occupancyCoverage)}% coverage`} detail={averageOccupancy ? 'Average connected Wi-Fi devices' : 'Calendar-based estimate used'} icon={Users} />
              <MetricCard label="Best holdout MAE" value={`${number(bestModel.mae)} kWh`} detail={`${bestModel.name} · last 20% held out`} icon={Gauge} />
            </section>
            <section className="panel consumption-panel"><div className="panel-heading"><div><h2>Actual vs. predicted</h2><p>Latest 48 hourly readings · lower is better</p></div><span className="select-button">Last 48 hours</span></div><div className="chart-legend"><span><i className="legend-dot legend-actual" /> Actual</span><span><i className="legend-dot legend-predicted" /> {result.selectedModel}</span></div><LineChart points={result.history} /></section>
            <div className="lower-grid">
              <section className="panel model-panel"><div className="panel-heading"><div><h2>Model breakdown</h2><p>Evaluated on unseen holdout rows</p></div><button className="text-link" type="button" onClick={() => navigate('Model analysis')}>Compare models <ArrowRight size={14} /></button></div><div className="model-table"><div className="model-row model-table-head"><span>MODEL</span><span>MAE</span><span>RMSE</span><span title="Weighted absolute percentage error; N/A when holdout actuals total zero">WAPE</span></div>{result.metrics.map((metric, index) => <div key={metric.name} className="model-row"><span className="model-name"><i className={`model-rank rank-${index + 1}`} />{metric.name}{index === 0 && <b>BEST</b>}</span><span>{number(metric.mae)}</span><span>{number(metric.rmse)}</span><span>{metric.wape === null ? 'N/A' : `${number(metric.wape)}%`}</span></div>)}</div></section>
              <section className="panel occupancy-panel"><div className="panel-heading"><div><h2>Occupancy signal</h2><p>Wi-Fi access point activity</p></div><span className="signal-icon"><Users size={16} /></span></div><div className="occupancy-body"><div className="occupancy-score">{Math.round(averageOccupancy || result.occupancyCoverage)}<small>{averageOccupancy ? 'devices avg.' : '% data coverage'}</small></div><div className="occupancy-bars" aria-label="Hourly occupancy pattern">{occupancyProfile.map((height, index) => <span key={index} title={`${index * 2}:00 occupancy activity`} style={{ height: `${height}%` }} />)}</div></div><div className="occupancy-foot"><span><i className="tiny-dot" /> Wi-Fi connection counts</span><button type="button" onClick={() => navigate('Data & uploads')}>View source <ArrowRight size={13} /></button></div></section>
            </div>
            <div className="footnote"><Sparkles size={14} /> Occupancy-aware regression and seasonal benchmark · {result.rowCount.toLocaleString()} hourly records · Data stays in this browser session</div>
          </>}
          {active === 'Data & uploads' && <section className="section-page"><div className="page-heading"><div><div className="eyebrow">DATA PIPELINE</div><h1>Data & uploads</h1><p>Your CSV is parsed in this browser. Validated readings go to the model service for analysis; uploads and reports are not saved to an account.</p></div><button className="button button-secondary" onClick={downloadTemplate}><ArrowDownToLine size={16} /> CSV template</button></div><div className={`upload-zone ${dragging ? 'upload-dragging' : ''}`} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); void acceptFile(event.dataTransfer.files[0]) }}><input ref={fileInput} type="file" accept=".csv,text/csv" className="sr-only" aria-label="Choose an energy dataset CSV" onChange={(event) => { void acceptFile(event.target.files?.[0]); event.currentTarget.value = '' }} /><div className="upload-icon"><Upload size={22} /></div><h2>Upload your hourly data</h2><p>Drop a CSV here, or choose a file from your computer.</p><button className="button button-primary" onClick={() => fileInput.current?.click()}><Upload size={16} /> Choose CSV file</button><small>CSV up to 20 MB · at least 24 hourly rows</small></div><section className="panel dataset-panel"><div className="panel-heading"><div><h2>Current dataset</h2><p>Recognized fields: timestamp + energy are required; temperature and Wi-Fi are optional.</p></div><button type="button" className="text-link" onClick={loadDemo}>Load demo dataset <ArrowRight size={14} /></button></div><div className="dataset-file"><span className="file-icon"><FileSpreadsheet size={18} /></span><span className="dataset-file-main"><strong>{fileName || 'No dataset uploaded'}</strong><small>{sourceKind === 'demo' ? 'Generated demo data' : sourceKind === 'upload' ? 'Uploaded and processed in this browser session' : 'Choose a CSV or load the demo dataset to begin'}</small></span><span className="file-rows">{result.rowCount.toLocaleString()} rows</span><span className={`file-check ${sourceKind === 'none' ? 'file-check-pending' : ''}`}>{sourceKind === 'none' ? 'Waiting for data' : <><Check size={15} /> Ready</>}</span></div><div className="field-chips"><span><i className={sourceKind === 'none' ? 'field-dot field-amber' : 'field-dot field-green'} />Timestamp</span><span><i className={sourceKind === 'none' ? 'field-dot field-amber' : 'field-dot field-green'} />Energy</span><span><i className={result.missingWeather || sourceKind === 'none' ? 'field-dot field-amber' : 'field-dot field-green'} />Temperature {result.missingWeather ? '· estimated' : ''}</span><span><i className={result.occupancyCoverage ? 'field-dot field-green' : 'field-dot field-amber'} />Wi-Fi occupancy {result.occupancyCoverage ? `· ${Math.round(result.occupancyCoverage)}% coverage` : '· calendar proxy'}</span></div></section><div className="pipeline-strip"><div><span className="pipeline-step">1</span><span><strong>Clean</strong><small>Skip invalid rows</small></span></div><ArrowRight size={16} /><div><span className="pipeline-step">2</span><span><strong>Align</strong><small>Sort by timestamp</small></span></div><ArrowRight size={16} /><div><span className="pipeline-step">3</span><span><strong>Estimate</strong><small>Wi-Fi or calendar</small></span></div><ArrowRight size={16} /><div><span className="pipeline-step">4</span><span><strong>Forecast</strong><small>24 hours ahead</small></span></div></div></section>}
          {active === 'Model analysis' && <section className="section-page"><div className="page-heading"><div><div className="eyebrow">EVALUATION</div><h1>Model analysis</h1><p>Compare baseline and boosted-tree models using a chronological holdout.</p></div><div className="heading-actions"><span className="holdout-badge"><Check size={14} /> 80 / 20 time split</span><button className="button button-secondary" type="button" onClick={() => void trainBoostedModels()} disabled={trainingModels}>{trainingModels ? <LoaderCircle className="save-spinner" size={15} /> : <Activity size={15} />} {boostedModelsReady ? 'Retrain tree models' : 'Train XGBoost + LightGBM'}</button></div></div><section className="panel model-analysis-panel"><div className="panel-heading"><div><h2>Holdout performance</h2><p>Lower error indicates a closer prediction. Metrics use {result.rowCount - Math.floor(result.rowCount * 0.8)} unseen readings.</p></div><span className="best-chip">BEST · {bestModel.name}</span></div><div className="analysis-table"><div className="analysis-row analysis-head"><span>MODEL</span><span>MAE <small>kWh</small></span><span>RMSE <small>kWh</small></span><span title="Weighted absolute percentage error; N/A when holdout actuals total zero">WAPE</span></div>{result.metrics.map((metric, index) => <div key={metric.name} className={`analysis-row ${index === 0 ? 'winning-row' : ''}`}><span><i className={`model-rank rank-${index + 1}`} /><strong>{metric.name}</strong>{index === 0 && <b>BEST</b>}</span><span><strong>{number(metric.mae)}</strong><div className="metric-track"><i style={{ width: `${Math.max(6, 100 * metric.mae / Math.max(result.metrics[0].mae, ...result.metrics.map((item) => item.mae)))}%` }} /></div></span><span>{number(metric.rmse)}</span><span>{metric.wape === null ? 'N/A' : `${number(metric.wape)}%`}</span></div>)}</div></section><div className="analysis-notes"><article className="note-card"><span className="note-symbol"><Activity size={18} /></span><div><strong>Occupancy-aware regression</strong><p>Gradient-trained regression features include hour, day, outdoor temperature and estimated occupancy. Wi-Fi counts are normalized to the dataset range.</p></div></article><article className="note-card"><span className="note-symbol note-symbol-neutral"><CalendarDays size={18} /></span><div><strong>Hourly seasonal baseline</strong><p>Predicts each hour using the training-set mean for that same hour of day. A simple benchmark for daily operating cycles.</p></div></article><article className="note-card"><span className="note-symbol"><Layers3 size={18} /></span><div><strong>Weighted ensemble</strong><p>Blends occupancy regression (65%) with the hourly baseline (35%). The final model is selected using holdout MAE.</p></div></article></div><div className="mvp-caveat"><CloudSun size={17} /><p><strong>Boosted-tree adapters:</strong> XGBoost and LightGBM run in the Python model service and are evaluated on the same chronological holdout as the local baselines.</p></div></section>}
          {active === 'Forecast' && <section className="section-page"><div className="page-heading"><div><div className="eyebrow">NEXT 24 HOURS</div><h1>Energy forecast</h1><p>Hourly outlook from the model with the lowest holdout MAE: {result.selectedModel}.</p></div><button className="button button-secondary" onClick={downloadReport}><ArrowDownToLine size={16} /> Export forecast</button></div><section className="panel forecast-panel"><div className="panel-heading"><div><h2>Projected hourly consumption</h2><p>Forecast begins one hour after the final dataset reading.</p></div><span className="forecast-tag"><span /> 24-hour outlook</span></div><div className="chart-legend"><span><i className="legend-dot legend-predicted" /> Predicted energy</span></div><LineChart points={result.forecast} showActual={false} /></section><div className="forecast-summary"><article><span>24h forecast average</span><strong>{number(result.forecast.reduce((sum, point) => sum + point.predicted, 0) / result.forecast.length)} kWh</strong></article><article><span>Expected peak</span><strong>{number(peakForecast)} kWh</strong><small>{timeLabel(result.forecast.find((point) => point.predicted === peakForecast)?.timestamp ?? result.forecast[0].timestamp)}</small></article><article><span>Forecast model</span><strong>{result.selectedModel}</strong><small>Lowest holdout MAE</small></article></div><section className="panel forecast-table-panel"><div className="panel-heading"><div><h2>Hourly schedule</h2><p>Estimated occupancy is based on calendar patterns for future timestamps.</p></div></div><div className="forecast-table-wrap"><table className="forecast-table"><thead><tr><th>TIME</th><th>ENERGY FORECAST</th><th>OCCUPANCY ESTIMATE</th><th>DEMAND</th></tr></thead><tbody>{result.forecast.slice(0, 12).map((point) => <tr key={point.timestamp}><td>{dateLabel(point.timestamp)} · {timeLabel(point.timestamp)}</td><td>{number(point.predicted)} kWh</td><td>{Math.round(point.occupancy)}%</td><td><span className={`demand-pill ${point.predicted > peakForecast * 0.8 ? 'demand-high' : ''}`}>{point.predicted > peakForecast * 0.8 ? 'Elevated' : 'Typical'}</span></td></tr>)}</tbody></table></div></section></section>}
          {active === 'Reports' && <section className="section-page"><div className="page-heading"><div><div className="eyebrow">FORECAST OUTPUT</div><h1>Reports</h1><p>Export an auditable CSV of recent actuals and the next-day forecast.</p></div><button className="button button-primary" onClick={downloadReport}><ArrowDownToLine size={16} /> Download CSV report</button></div><section className="panel report-card"><div className="report-art"><BarChart3 size={27} /><span>CSV</span></div><div className="report-info"><span className="eyebrow">ENERGY PREDICTION REPORT</span><h2>{fileName.replace(/\.csv$/i, '')} · forecast summary</h2><p>The source CSV is not stored. Its readings are sent to the model service for analysis; the report is generated in this browser.</p><div className="report-meta"><span><Database size={14} /> {result.rowCount.toLocaleString()} input rows</span><span><Activity size={14} /> {result.metrics.length} models evaluated</span><span><Check size={14} /> Session report ready</span></div></div><button type="button" className="icon-button report-download" aria-label="Download report" onClick={downloadReport}><ArrowDownToLine size={17} /></button></section><section className="panel report-metrics"><div className="panel-heading"><div><h2>Included performance summary</h2><p>Chronological holdout metrics, sorted by MAE.</p></div></div><div className="report-metric-list">{result.metrics.map((metric, index) => <div key={metric.name}><span className="metric-place">0{index + 1}</span><strong>{metric.name}</strong><span>{number(metric.mae)} kWh MAE</span><span>{number(metric.rmse)} kWh RMSE</span></div>)}</div></section><div className="report-footnote"><span className="status-dot" /> Uploaded files and reports are not saved. Readings are used for analysis only; exports are generated in this browser.</div></section>}
          <footer className="app-footer"><span>EnergyPredict <i /> MVP</span><span>Occupancy-aware building forecasting</span><button type="button" onClick={() => navigate('Data & uploads')}>Data documentation <ArrowRight size={13} /></button></footer>
        </div>
      </main>
    </div>
  )
}
