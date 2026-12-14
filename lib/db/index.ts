import { drizzle } from 'drizzle-orm/node-postgres'
import { Pool } from 'pg'
import * as schema from './schema'

const connectionString = process.env.DATABASE_URL ?? process.env.POSTGRES_URL

const globalForDb = globalThis as typeof globalThis & { energyPredictPool?: Pool }
export const pool = globalForDb.energyPredictPool ?? new Pool({
  connectionString,
  max: 4,
  idleTimeoutMillis: 20_000,
  connectionTimeoutMillis: 5_000,
})

if (process.env.NODE_ENV !== 'production') globalForDb.energyPredictPool = pool

export const db = drizzle(pool, { schema })
