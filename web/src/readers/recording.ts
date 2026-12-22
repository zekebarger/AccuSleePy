import { type DecodedArray, parquetMetadataAsync, parquetRead, parquetSchema } from 'hyparquet'
import { compressors } from 'hyparquet-compressors'
import { ChunkedSignal } from '../signal'
import { findColumn, readCsv } from './csv'

const COLUMNS = ['eeg', 'emg']

export interface Recording {
  eeg: ChunkedSignal
  emg: ChunkedSignal
}

type ProgressHandler = (fraction: number) => void

/** Convert values to single precision. Anything that isn't a number becomes NaN. */
function toFloat32(values: DecodedArray): Float32Array {
  if (values instanceof Float32Array) return values
  if (values instanceof Float64Array || values instanceof Int32Array) {
    return Float32Array.from(values)
  }
  const output = new Float32Array(values.length)
  for (let i = 0; i < values.length; i++) {
    const value: unknown = values[i]
    output[i] = typeof value === 'number' || typeof value === 'bigint' ? Number(value) : NaN
  }
  return output
}

async function readParquetRecording(file: File, onProgress: ProgressHandler): Promise<Recording> {
  const buffer = {
    byteLength: file.size,
    slice: (start: number, end?: number) => file.slice(start, end).arrayBuffer(),
  }
  const metadata = await parquetMetadataAsync(buffer).catch((error) => {
    console.error(error)
    throw new Error("This Parquet file can't be read. It might be damaged or incomplete.")
  })
  const names = parquetSchema(metadata).children.map((column) => column.element.name)
  for (const column of COLUMNS) findColumn(names, column)

  const signals = COLUMNS.map(() => new ChunkedSignal())
  const nRows = Number(metadata.num_rows)
  let rowStart = 0
  // only keep one row group in memory at a time
  for (const rowGroup of metadata.row_groups) {
    const rowEnd = rowStart + Number(rowGroup.num_rows)
    if (rowEnd === rowStart) continue
    const chunks: { start: number; values: DecodedArray }[][] = COLUMNS.map(() => [])
    await parquetRead({
      file: buffer,
      metadata,
      compressors,
      columns: COLUMNS,
      rowStart,
      rowEnd,
      // errors here would be ignored, so wait until later to process the data
      onChunk: ({ columnName, columnData, rowStart: start }) => {
        chunks[COLUMNS.indexOf(columnName)].push({ start, values: columnData })
      },
    })
    chunks.forEach((columnChunks, i) => {
      columnChunks.sort((a, b) => a.start - b.start)
      for (const { values } of columnChunks) signals[i].append(toFloat32(values))
      if (signals[i].length !== rowEnd) {
        throw new Error(`Part of the "${COLUMNS[i]}" column couldn't be read`)
      }
    })
    rowStart = rowEnd
    onProgress(rowEnd / nRows)
  }
  const [eeg, emg] = signals
  return { eeg, emg }
}

async function readCsvRecording(file: File, onProgress: ProgressHandler): Promise<Recording> {
  const eeg = new ChunkedSignal()
  const emg = new ChunkedSignal()
  let bytesRead = 0
  const countBytes = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      bytesRead += chunk.length
      controller.enqueue(chunk)
    },
  })
  await readCsv(
    file.stream().pipeThrough(countBytes),
    () => COLUMNS,
    ([eegValues, emgValues]) => {
      eeg.append(Float32Array.from(eegValues))
      emg.append(Float32Array.from(emgValues))
      onProgress(bytesRead / file.size)
    },
  )
  return { eeg, emg }
}

function checkForMissingValues(signal: ChunkedSignal, name: string): void {
  let count = 0
  let first = 0
  let position = 0
  for (const chunk of signal.chunks()) {
    for (let i = 0; i < chunk.length; i++) {
      if (!Number.isFinite(chunk[i]) && count++ === 0) first = position + i
    }
    position += chunk.length
  }
  if (count > 0) {
    throw new Error(
      `The ${name} has ${count.toLocaleString('en')} missing or invalid ` +
        `value${count === 1 ? '' : 's'}. The first is sample ${(first + 1).toLocaleString('en')}.`,
    )
  }
}

/** Read the EEG and EMG from a CSV or Parquet file. */
export async function readRecording(file: File, onProgress: ProgressHandler): Promise<Recording> {
  const extension = file.name.split('.').pop()?.toLowerCase()
  if (extension !== 'csv' && extension !== 'parquet') {
    throw new Error('The recording must be a .csv or .parquet file')
  }
  // check the contents instead of the name, in case the file has the wrong extension
  const isParquet = (await file.slice(0, 4).text()) === 'PAR1'
  const read = isParquet ? readParquetRecording : readCsvRecording
  const recording = await read(file, onProgress)

  if (recording.eeg.length === 0) throw new Error('The recording is empty')
  checkForMissingValues(recording.eeg, 'EEG')
  checkForMissingValues(recording.emg, 'EMG')
  return recording
}
