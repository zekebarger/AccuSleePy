import { readCsv } from './csv'

const LABEL_COLUMN = 'brain_state'
const CONFIDENCE_COLUMN = 'confidence_score'

export interface LabelFile {
  labels: Float64Array
  confidence: Float64Array | null
}

function concatenate(chunks: Float64Array[]): Float64Array {
  const output = new Float64Array(chunks.reduce((total, chunk) => total + chunk.length, 0))
  let offset = 0
  for (const chunk of chunks) {
    output.set(chunk, offset)
    offset += chunk.length
  }
  return output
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
