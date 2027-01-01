import { api } from './client'
import type { JobStatus, Mode, Strategy, DatasetName } from '../types/api'

export const startTraining = (params: {
  mode: Mode
  dataset: DatasetName
  num_seeds: number
  start_seed: number
  strategies: Strategy[]
}) => api.post<{ job_id: string; message: string }>('/api/train', params)

export const getJob = (jobId: string) =>
  api.get<JobStatus>(`/api/train/${jobId}`)

export const listJobs = () =>
  api.get<{ jobs: JobStatus[]; total: number }>('/api/train')

export const cancelJob = (jobId: string) =>
  api.delete(`/api/train/${jobId}`)
