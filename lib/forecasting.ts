export type EnergyRow = {
  timestamp: string
  energy: number
  temperature: number | null
  wifi: number | null
}

export type ForecastPoint = {
  timestamp: string
  actual?: number
  predicted: number
  occupancy: number
}

export type ModelMetric = {
  name: string
  mae: number
  rmse: number
  wape: number | null
}

export type ForecastResult = {
  history: ForecastPoint[]
  forecast: ForecastPoint[]
  metrics: ModelMetric[]
  selectedModel: string
  occupancyCoverage: number
  rowCount: number
  missingWeather: number
  dateRange: string
}

type BoostedModelResult = Pick<ForecastResult, 'history' | 'forecast' | 'metrics' | 'selectedModel'>

export async function addBoostedModelAdapters(rows: EnergyRow[], baseline: ForecastResult): Promise<ForecastResult> {
  const response = await fetch('/api/forecast-models', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rows }),
  })
  const payload = await response.json() as BoostedModelResult & { error?: string }
  if (!response.ok) throw new Error(payload.error ?? 'Boosted model evaluation failed.')
  const metrics = [...baseline.metrics, ...payload.metrics].sort((a, b) => a.mae - b.mae)
  const selected = metrics[0]
  const selectedIsBoosted = selected.name === 'XGBoost' || selected.name === 'LightGBM'
  return {
    ...baseline,
    metrics,
    selectedModel: selected.name,
    history: selectedIsBoosted ? payload.history : baseline.history,
    forecast: selectedIsBoosted ? payload.forecast : baseline.forecast,
  }
}

const hourOf = (row: EnergyRow) => new Date(row.timestamp).getHours()
const dayOfWeek = (row: EnergyRow) => new Date(row.timestamp).getDay()

function occupancyFor(row: EnergyRow, maxWifi: number) {
  if (row.wifi === null || maxWifi <= 0) {
    const hour = hourOf(row)
    return hour >= 8 && hour < 18 && dayOfWeek(row) > 0 && dayOfWeek(row) < 6 ? 0.62 : 0.18
  }
  return Math.max(0, Math.min(1, row.wifi / maxWifi))
}

function features(row: EnergyRow, index: number, maxWifi: number, averageTemp: number) {
  const hour = hourOf(row)
  const day = dayOfWeek(row)
  const occupancy = occupancyFor(row, maxWifi)
  const temperature = row.temperature ?? averageTemp
  return [
    1,
    Math.sin((2 * Math.PI * hour) / 24),
    Math.cos((2 * Math.PI * hour) / 24),
    Math.sin((2 * Math.PI * day) / 7),
    Math.cos((2 * Math.PI * day) / 7),
    (temperature - averageTemp) / 15,
    occupancy,
    index / 1000,
  ]
}

function fitLinear(rows: EnergyRow[], maxWifi: number, averageTemp: number) {
  const weights = Array(8).fill(0) as number[]
  const learningRate = 0.035
  for (let epoch = 0; epoch < 900; epoch++) {
    const gradient = Array(8).fill(0) as number[]
    for (let i = 0; i < rows.length; i++) {
      const vector = features(rows[i], i, maxWifi, averageTemp)
      const error = vector.reduce((sum, value, column) => sum + value * weights[column], 0) - rows[i].energy
      for (let column = 0; column < weights.length; column++) gradient[column] += error * vector[column]
    }
    for (let column = 0; column < weights.length; column++) {
      weights[column] -= (learningRate * gradient[column]) / rows.length
    }
  }
  return (row: EnergyRow, index: number) => Math.max(0, features(row, index, maxWifi, averageTemp).reduce((sum, value, column) => sum + value * weights[column], 0))
}

function metrics(actual: number[], predicted: number[]): Omit<ModelMetric, 'name'> {
  const errors = actual.map((value, index) => value - predicted[index])
  const actualTotal = actual.reduce((sum, value) => sum + Math.abs(value), 0)
  const absoluteErrorTotal = errors.reduce((sum, value) => sum + Math.abs(value), 0)
  return {
    mae: absoluteErrorTotal / errors.length,
    rmse: Math.sqrt(errors.reduce((sum, value) => sum + value * value, 0) / errors.length),
    wape: actualTotal > 0 ? (absoluteErrorTotal / actualTotal) * 100 : null,
  }
}

export function analyzeEnergyRows(input: EnergyRow[]): ForecastResult {
  const rows = input
    .filter((row) => Number.isFinite(Date.parse(row.timestamp)) && Number.isFinite(row.energy) && row.energy >= 0)
    .sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp))
  if (rows.length < 24) throw new Error('Upload at least 24 hourly energy rows to train and evaluate a forecast.')

  const split = Math.max(12, Math.min(rows.length - 1, Math.floor(rows.length * 0.8)))
  const training = rows.slice(0, split)
  const holdout = rows.slice(split)
  const maxWifi = Math.max(1, ...training.map((row) => row.wifi ?? 0))
  const observedTemps = training.flatMap((row) => row.temperature === null ? [] : [row.temperature])
  const averageTemp = observedTemps.length ? observedTemps.reduce((sum, value) => sum + value, 0) / observedTemps.length : 18
  const regression = fitLinear(training, maxWifi, averageTemp)
  const hourMeans = Array.from({ length: 24 }, (_, hour) => {
    const values = training.filter((row) => hourOf(row) === hour).map((row) => row.energy)
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : training.reduce((sum, row) => sum + row.energy, 0) / training.length
  })
  const actual = holdout.map((row) => row.energy)
  const regPredictions = holdout.map((row, index) => regression(row, split + index))
  const baselinePredictions = holdout.map((row) => hourMeans[hourOf(row)])
  const ensemblePredictions = holdout.map((_, index) => 0.65 * regPredictions[index] + 0.35 * baselinePredictions[index])
  const evaluated = [
    { name: 'Occupancy regression', ...metrics(actual, regPredictions) },
    { name: 'Hourly seasonal baseline', ...metrics(actual, baselinePredictions) },
    { name: 'Weighted ensemble', ...metrics(actual, ensemblePredictions) },
  ].sort((a, b) => a.mae - b.mae)
  const selectedModel = evaluated[0].name
  const predictSelected = (row: EnergyRow, index: number) => {
    if (selectedModel === 'Occupancy regression') return regression(row, index)
    if (selectedModel === 'Hourly seasonal baseline') return hourMeans[hourOf(row)]
    return 0.65 * regression(row, index) + 0.35 * hourMeans[hourOf(row)]
  }

  const historyStart = Math.max(0, rows.length - 48)
  const history = rows.slice(historyStart).map((row, offset) => {
    const index = historyStart + offset
    return { timestamp: row.timestamp, actual: row.energy, predicted: predictSelected(row, index), occupancy: occupancyFor(row, maxWifi) * 100 }
  })
  const lastTime = Date.parse(rows[rows.length - 1].timestamp)
  const forecast = Array.from({ length: 24 }, (_, step) => {
    const date = new Date(lastTime + (step + 1) * 3_600_000)
    const row: EnergyRow = { timestamp: date.toISOString(), energy: 0, temperature: averageTemp, wifi: null }
    return { timestamp: row.timestamp, predicted: predictSelected(row, rows.length + step), occupancy: occupancyFor(row, maxWifi) * 100 }
  })
  const occupiedRows = rows.filter((row) => row.wifi !== null).length
  const formatDate = (timestamp: string) => {
    const date = new Date(timestamp)
    return `${date.getUTCMonth() + 1}/${date.getUTCDate()}/${date.getUTCFullYear()}`
  }
  const start = formatDate(rows[0].timestamp)
  const end = formatDate(rows[rows.length - 1].timestamp)
  return {
    history,
    forecast,
    metrics: evaluated,
    selectedModel,
    occupancyCoverage: (occupiedRows / rows.length) * 100,
    rowCount: rows.length,
    missingWeather: rows.filter((row) => row.temperature === null).length,
    dateRange: `${start} – ${end}`,
  }
}

function parseCsvLine(line: string) {
  const cells: string[] = []
  let value = ''
  let quoted = false
  for (let i = 0; i < line.length; i++) {
    const char = line[i]
    if (char === '"' && line[i + 1] === '"' && quoted) { value += '"'; i++ }
    else if (char === '"') quoted = !quoted
    else if (char === ',' && !quoted) { cells.push(value.trim()); value = '' }
    else value += char
  }
  cells.push(value.trim())
  return cells
}

export function parseEnergyCsv(text: string): EnergyRow[] {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((line) => line.trim())
  if (lines.length < 2) throw new Error('The CSV needs a header row and at least one data row.')
  const headers = parseCsvLine(lines[0]).map((value) => value.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, ''))
  const pick = (aliases: string[]) => headers.findIndex((header) => aliases.some((alias) => header === alias || header.includes(alias)))
  const timeIndex = pick(['timestamp', 'datetime', 'date_time', 'time', 'date'])
  const energyIndex = pick(['energy', 'consumption', 'kwh', 'load', 'power'])
  const tempIndex = pick(['temperature', 'temp', 'outdoor_temp'])
  const wifiIndex = pick(['wifi', 'ap_count', 'occupancy', 'connections', 'devices'])
  if (timeIndex < 0 || energyIndex < 0) throw new Error('Could not identify required columns. Include a timestamp/date column and an energy/kWh/consumption column.')
  const parseNumber = (value: string | undefined) => {
    if (!value?.trim()) return null
    const number = Number(value.replace(/,/g, ''))
    return Number.isFinite(number) ? number : null
  }
  const rows = lines.slice(1).map((line) => {
    const cells = parseCsvLine(line)
    return {
      timestamp: cells[timeIndex] ?? '',
      energy: parseNumber(cells[energyIndex]) ?? Number.NaN,
      temperature: tempIndex < 0 ? null : parseNumber(cells[tempIndex]),
      wifi: wifiIndex < 0 ? null : parseNumber(cells[wifiIndex]),
    }
  }).filter((row) => Number.isFinite(Date.parse(row.timestamp)) && Number.isFinite(row.energy) && row.energy >= 0)
  if (rows.length < 24) throw new Error(`Only ${rows.length} valid rows found. Include at least 24 hourly records; invalid or incomplete rows are skipped.`)
  return rows
}

export function createDemoRows(): EnergyRow[] {
  const rows: EnergyRow[] = []
  const start = new Date('2025-03-03T00:00:00Z').getTime()
  for (let index = 0; index < 24 * 21; index++) {
    const date = new Date(start + index * 3_600_000)
    const hour = date.getUTCHours()
    const weekday = date.getUTCDay() > 0 && date.getUTCDay() < 6
    const occupancy = weekday && hour >= 8 && hour < 18 ? 36 + 12 * Math.sin((hour / 18) * Math.PI) : 5 + (hour % 4)
    const temperature = 8 + 7 * Math.sin((index / 24 / 21) * 2 * Math.PI) + 3 * Math.sin((hour / 24) * 2 * Math.PI)
    const energy = 48 + occupancy * 1.15 + Math.max(0, 18 - temperature) * 0.72 + 8 * Math.sin((hour / 24) * 2 * Math.PI) + (index % 13) * 0.28
    rows.push({ timestamp: date.toISOString(), energy: Math.max(8, energy), temperature, wifi: occupancy })
  }
  return rows
}
