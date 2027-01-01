import { api } from './client'
import type { ComparisonData, Mode, ExplainResponse, DatasetName } from '../types/api'

export const getComparison = (mode: Mode, dataset: DatasetName = 'mnist') =>
  api.get<ComparisonData>(`/api/results/compare/${mode}?dataset=${dataset}`)

export const listResults = () =>
  api.get('/api/results')

export const getExplanation = (jobId: string) =>
  api.get<ExplainResponse>(`/api/results/explain/${jobId}`)
