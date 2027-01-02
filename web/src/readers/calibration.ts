import type { Calibration } from '../worker/protocol'
import { concatenate, readCsv } from './csv'

export const MEAN_COLUMN = 'mixture_mean'
const SD_COLUMN = 'mixture_sd'

/** Read a calibration file. This doesn't validate the values. */
export async function readCalibration(file: File): Promise<Calibration> {
  const chunks: Float64Array[][] = []
  await readCsv(
    file.stream(),
    () => [MEAN_COLUMN, SD_COLUMN],
    (values) => chunks.push(values),
  )
  return {
    means: concatenate(chunks.map(([means]) => means)),
    sds: concatenate(chunks.map(([, sds]) => sds)),
  }
}

/** Create the contents of a calibration file, in the same format as the desktop app. */
export function formatCalibration({ means, sds }: Calibration): string {
  const lines = Array.from(means, (mean, i) => `${mean},${sds[i]}`)
  return `${MEAN_COLUMN},${SD_COLUMN}\n${lines.join('\n')}\n`
}
