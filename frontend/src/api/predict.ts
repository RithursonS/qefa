import { api } from './client'
import type { PredictResponse, NoiseSweepResponse } from '../types/api'

export const predict = (image_b64: string, noise_level = 0, dataset = 'mnist') =>
  api.post<PredictResponse>('/api/predict', { image_b64, noise_level, dataset })

export const noiseSweep = (image_b64: string, noise_levels?: number[], dataset = 'mnist') =>
  api.post<NoiseSweepResponse>('/api/predict/sweep', { image_b64, noise_levels, dataset })

export const getLoadedModels = () =>
  api.get<{ loaded: string[]; ready: boolean }>('/api/predict/models')
