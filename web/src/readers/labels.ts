import type { BrainState } from '../config'
import { concatenate, readCsv } from './csv'

export const LABEL_COLUMN = 'brain_state'
const CONFIDENCE_COLUMN = 'confidence_score'

export interface LabelFile {
  labels: Float64Array
  confidence: Float64Array | null
}

/** Read brain state labels and confidence scores. This doesn't validate them. */
export async function readLabels(file: File): Promise<LabelFile> {
  const chunks: Float64Array[][] = []
  await readCsv(
    file.stream(),
    (names) =>
      names.includes(CONFIDENCE_COLUMN) ? [LABEL_COLUMN, CONFIDENCE_COLUMN] : [LABEL_COLUMN],
    (values) => chunks.push(values),
  )
  return {
    labels: concatenate(chunks.map(([labels]) => labels)),
    confidence:
      chunks.length > 0 && chunks[0].length > 1
        ? concatenate(chunks.map(([, confidence]) => confidence))
        : null,
  }
}

/** Count how many epochs have each label that's needed for calibration or training. */
export function countLabels(labels: ArrayLike<number>, brainStates: BrainState[]) {
  return brainStates
    .filter((state) => state.is_scored)
    .map(({ name, digit }) => {
      let count = 0
      for (let i = 0; i < labels.length; i++) if (labels[i] === digit) count++
      return { name, count }
    })
}

/** Describe the output of countLabels(), e.g. "REM: 12, Wake: 1,200". */
export const describeCounts = (counts: ReturnType<typeof countLabels>) =>
  counts.map(({ name, count }) => `${name}: ${count.toLocaleString('en')}`).join(', ')

/** Create the contents of a label file, in the same format as the desktop app. */
export function formatLabels(
  labels: ArrayLike<number>,
  confidence: ArrayLike<number> | null = null,
): string {
  if (!confidence) return `${LABEL_COLUMN}\n${Array.from(labels).join('\n')}\n`
  const lines = Array.from(labels, (label, i) => {
    const score = confidence[i]
    return `${label},${Number.isNaN(score) ? '' : score}`
  })
  return `${LABEL_COLUMN},${CONFIDENCE_COLUMN}\n${lines.join('\n')}\n`
}
