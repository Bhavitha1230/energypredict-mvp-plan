import { NextResponse } from 'next/server'

export const runtime = 'nodejs'

const maxRequestBytes = 4_000_000
const maxRows = 15_000

export async function POST(request: Request) {
  if (request.headers.get('origin') !== new URL(request.url).origin) {
    return NextResponse.json({ error: 'Same-origin requests only.' }, { status: 403 })
  }
  const contentLength = Number(request.headers.get('content-length') ?? 0)
  if (contentLength > maxRequestBytes) {
    return NextResponse.json({ error: 'This dataset is too large for boosted-model evaluation. Use at most 15,000 hourly rows.' }, { status: 413 })
  }

  let body: unknown
  try {
    const raw = await request.text()
    if (new TextEncoder().encode(raw).byteLength > maxRequestBytes) {
      return NextResponse.json({ error: 'This dataset is too large for boosted-model evaluation.' }, { status: 413 })
    }
    body = JSON.parse(raw)
  } catch {
    return NextResponse.json({ error: 'A valid JSON request is required.' }, { status: 400 })
  }

  if (!body || typeof body !== 'object' || !Array.isArray((body as { rows?: unknown }).rows)) {
    return NextResponse.json({ error: 'A rows array is required.' }, { status: 400 })
  }
  const rows = (body as { rows: unknown[] }).rows
  if (rows.length < 24 || rows.length > maxRows) {
    return NextResponse.json({ error: `Provide between 24 and ${maxRows.toLocaleString()} valid rows.` }, { status: 400 })
  }
  for (const row of rows) {
    if (!row || typeof row !== 'object') return NextResponse.json({ error: 'Invalid energy row.' }, { status: 400 })
    const item = row as Record<string, unknown>
    if (typeof item.timestamp !== 'string' || !Number.isFinite(Date.parse(item.timestamp)) || typeof item.energy !== 'number' || !Number.isFinite(item.energy) || item.energy < 0 || item.energy > 1_000_000 || (item.temperature !== null && item.temperature !== undefined && (typeof item.temperature !== 'number' || !Number.isFinite(item.temperature) || item.temperature < -100 || item.temperature > 100)) || (item.wifi !== null && item.wifi !== undefined && (typeof item.wifi !== 'number' || !Number.isFinite(item.wifi) || item.wifi < 0 || item.wifi > 10_000_000))) {
      return NextResponse.json({ error: 'One or more energy rows contain invalid values.' }, { status: 400 })
    }
  }

  const serviceUrl = process.env.ENERGY_ML_SERVICE_URL ?? 'http://127.0.0.1:8000'
  const serviceToken = process.env.ENERGY_ML_SERVICE_TOKEN
  if (process.env.ENERGY_ML_SERVICE_URL && !serviceToken) {
    return NextResponse.json({ error: 'Configure ENERGY_ML_SERVICE_TOKEN alongside ENERGY_ML_SERVICE_URL before using a remote model service.' }, { status: 503 })
  }
  try {
    const response = await fetch(`${serviceUrl.replace(/\/$/, '')}/forecast`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(serviceToken ? { Authorization: `Bearer ${serviceToken}` } : {}) },
      body: JSON.stringify({ rows }),
      signal: AbortSignal.timeout(120_000),
      cache: 'no-store',
    })
    const payload = await response.json()
    return NextResponse.json(payload, { status: response.status })
  } catch {
    return NextResponse.json({ error: 'The XGBoost and LightGBM service is unavailable. Start the ML service or configure ENERGY_ML_SERVICE_URL.' }, { status: 503 })
  }
}
