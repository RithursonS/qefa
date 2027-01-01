import type { Strategy } from '../../types/api'

const MAP: Record<Strategy, string> = {
  fedavg:       'badge-fedavg',
  fedprox:      'badge-fedprox',
  qefa:         'badge-qefa',
  fedprox_qefa: 'badge-purple',
}

const LABEL: Record<Strategy, string> = {
  fedavg:       'FedAvg',
  fedprox:      'FedProx',
  qefa:         'FedAvg+QEFA',
  fedprox_qefa: 'FedProx+QEFA',
}

export default function StrategyBadge({ strategy }: { strategy: Strategy }) {
  return (
    <span className={MAP[strategy]}>
      {LABEL[strategy]}
    </span>
  )
}
