'use client'

import dynamic from 'next/dynamic'

const EnergyDashboard = dynamic(
  () => import('@/components/energy-dashboard').then((module) => module.EnergyDashboard),
  {
    ssr: false,
    loading: () => <div className="app-shell" aria-busy="true">Loading dashboard…</div>,
  },
)

export default function Page() {
  return <EnergyDashboard />
}
