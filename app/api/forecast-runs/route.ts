import { NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { energyForecastRuns } from '@/lib/db/schema'

export const runtime = 'nodejs'

const allowedMetrics = new Set(['Occupancy regression', 'Hourly seasonal baseline', 'Weighted ensemble', 'XGBoost', 'LightGBM'])

export async function POST(request: Request) {
  const connectionString = process.env.DATABASE_URL ?? process.env.POSTGRES_URL
  if (!connectionString) return NextResponse.json({ error: 'Database connection is not configured.' }, { status: 503 })
  if (request.headers.get('origin') !== new URL(request.url).origin) {
    return NextResponse.json({ error: 'Same-origin requests only.' }, { status: 403 })
  }

  let body: unknown
  try {
    if (Number(request.headers.get('content-length') ?? 0) > 20_000) {
      return NextResponse.json({ error: 'Request is too large.' }, { status: 413 })
    }
    const rawBody = await request.text()
    if (rawBody.length > 20_000) return NextResponse.json({ error: 'Request is too large.' }, { status: 413 })
    body = JSON.parse(rawBody)
  } catch {
    return NextResponse.json({ error: 'A valid JSON request is required.' }, { status: 400 })
  }

  if (!body || typeof body !== 'object') return NextResponse.json({ error: 'Invalid request.' }, { status: 400 })
  const input = body as Record<string, unknown>
  const fileName = typeof input.fileName === 'string' ? input.fileName.trim().slice(0, 120) : ''
  const rowCount = input.rowCount
  const metrics = input.metrics
  if (!fileName || typeof rowCount !== 'number' || !Number.isInteger(rowCount) || rowCount < 24 || rowCount > 2_000_000 || !Array.isArray(metrics) || metrics.length < 3 || metrics.length > 5) {
    return NextResponse.json({ error: 'Forecast metadata did not pass validation.' }, { status: 400 })
  }

  const cleanMetrics = []
  for (const item of metrics) {
    if (!item || typeof item !== 'object') return NextResponse.json({ error: 'Invalid model metrics.' }, { status: 400 })
    const metric = item as Record<string, unknown>
    if (typeof metric.name !== 'string' || !allowedMetrics.has(metric.name) || !['mae', 'rmse', 'mape'].every((key) => typeof metric[key] === 'number' && Number.isFinite(metric[key]) && (metric[key] as number) >= 0 && (metric[key] as number) < 1_000_000)) {
      return NextResponse.json({ error: 'Invalid model metrics.' }, { status: 400 })
    }
    cleanMetrics.push({ name: metric.name, mae: metric.mae, rmse: metric.rmse, mape: metric.mape })
  }

  try {
    const [saved] = await db.insert(energyForecastRuns).values({ fileName, rowCount, payload: { metrics: cleanMetrics } }).returning({ id: energyForecastRuns.id, createdAt: energyForecastRuns.createdAt })
    return NextResponse.json({ id: saved.id, createdAt: saved.createdAt }, { status: 201 })
  } catch {
    return NextResponse.json({ error: 'Could not save the run right now.' }, { status: 503 })
  }
}

export async function GET() {
  return NextResponse.json({ error: 'Run history is not exposed without user accounts.' }, { status: 404 })
}
