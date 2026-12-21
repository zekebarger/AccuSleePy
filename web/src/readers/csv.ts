const NEWLINE = 10
const CARRIAGE_RETURN = 13
const QUOTE = 34
const PLUS = 43
const COMMA = 44
const MINUS = 45
const PERIOD = 46
const ZERO = 48

const POWERS_OF_10 = Array.from({ length: 23 }, (_, i) => Number(`1e${i}`))

const decoder = new TextDecoder()

export type ColumnHandler = (values: Float64Array[]) => void

/**
 * Convert part of a buffer to a number, or NaN if it is missing or invalid.
 *
 * Decoding each value as a string would be slow for long recordings, so we
 * handle ordinary decimal numbers directly. The result is exact for up to 15
 * digits. With more digits, the relative error could be around 1e-15, which is
 * much smaller than the error from storing signals in single precision.
 */
export function parseNumber(bytes: Uint8Array, start: number, end: number): number {
  let i = start
  const negative = bytes[i] === MINUS
  if (negative || bytes[i] === PLUS) i++
  let mantissa = 0
  let nDigits = 0
  let nDecimals = 0
  let afterPeriod = false
  for (; i < end; i++) {
    const digit = bytes[i] - ZERO
    if (digit >= 0 && digit <= 9) {
      mantissa = mantissa * 10 + digit
      nDigits++
      if (afterPeriod) nDecimals++
    } else if (bytes[i] === PERIOD && !afterPeriod) {
      afterPeriod = true
    } else {
      break
    }
  }
  if (i === end && nDigits > 0 && nDecimals <= 22) {
    const value = mantissa / POWERS_OF_10[nDecimals]
    return negative ? -value : value
  }

  let text = decoder.decode(bytes.subarray(start, end)).trim()
  if (text.startsWith('"') && text.endsWith('"')) text = text.slice(1, -1).trim()
  return text === '' ? NaN : Number(text)
}

function parseHeader(line: Uint8Array): string[] {
  return decoder
    .decode(line)
    .replace(/^\uFEFF/, '')
    .split(',')
    .map((name) => name.trim().replace(/^"(.*)"$/, '$1'))
}

/** Find a column, or explain what's wrong with the file. */
export function findColumn(names: string[], name: string): number {
  const index = names.indexOf(name)
  if (index !== -1) return index
  if (names.some((n) => /[;\t]/.test(n))) {
    throw new Error('The columns in this file must be separated by commas')
  }
  const found = names.slice(0, 10).map((n) => `"${n}"`)
  throw new Error(
    `There is no "${name}" column in this file. It contains: ${found.join(', ')}` +
      (names.some((n) => n.toLowerCase() === name) ? '. Column names must be lowercase.' : ''),
  )
}

/**
 * Read numeric columns from a CSV file, without loading all of it at once.
 *
 * @param stream contents of the file
 * @param selectColumns given the names of all columns, returns the ones to read
 * @param onValues called with consecutive groups of values from each column
 */
export async function readCsv(
  stream: ReadableStream<Uint8Array>,
  selectColumns: (names: string[]) => string[],
  onValues: ColumnHandler,
): Promise<void> {
  /** position in the output for each column in the file, or -1 */
  let outputIndex: number[] | null = null
  let nOutputs = 0
  /** incomplete line at the end of the previous chunk */
  let remainder = new Uint8Array(0)

  /** Process a buffer containing complete lines. */
  function parseLines(bytes: Uint8Array): void {
    let position = 0
    if (outputIndex === null) {
      let end = bytes.indexOf(NEWLINE)
      if (end === -1) end = bytes.length
      const names = parseHeader(bytes.subarray(0, end))
      const selected = selectColumns(names)
      const indices = selected.map((name) => findColumn(names, name))
      nOutputs = selected.length
      outputIndex = Array.from({ length: Math.max(...indices) + 1 }, (_, i) => indices.indexOf(i))
      position = end + 1
    }

    const nColumns = outputIndex.length
    let nLines = 1
    for (let i = position; i < bytes.length; i++) if (bytes[i] === NEWLINE) nLines++
    const values = Array.from({ length: nOutputs }, () => new Float64Array(nLines).fill(NaN))

    let line = 0
    while (position < bytes.length) {
      let lineEnd = bytes.indexOf(NEWLINE, position)
      if (lineEnd === -1) lineEnd = bytes.length
      const nextLine = lineEnd + 1
      if (lineEnd > position && bytes[lineEnd - 1] === CARRIAGE_RETURN) lineEnd--
      // like pandas, skip blank lines
      if (lineEnd > position) {
        for (let column = 0; column < nColumns && position <= lineEnd; column++) {
          let end = position
          if (bytes[end] === QUOTE) {
            // skip to the closing quote, in case there are commas inside
            end++
            while (end < lineEnd && bytes[end] !== QUOTE) end++
          }
          while (end < lineEnd && bytes[end] !== COMMA) end++
          const output = outputIndex[column]
          if (output !== -1) values[output][line] = parseNumber(bytes, position, end)
          position = end + 1
        }
        line++
      }
      position = nextLine
    }
    if (line > 0) onValues(values.map((v) => v.subarray(0, line)))
  }

  const reader = stream.getReader()
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const end = value.lastIndexOf(NEWLINE) + 1
      const complete = new Uint8Array(end > 0 ? remainder.length + end : 0)
      if (end > 0) {
        complete.set(remainder)
        complete.set(value.subarray(0, end), remainder.length)
        remainder = value.slice(end)
        parseLines(complete)
      } else {
        const longer = new Uint8Array(remainder.length + value.length)
        longer.set(remainder)
        longer.set(value, remainder.length)
        remainder = longer
      }
    }
  } finally {
    // stop reading if there was an error
    await reader.cancel().catch(() => {})
  }
  if (remainder.length > 0) parseLines(remainder)
  if (outputIndex === null) throw new Error('The file is empty')
}
