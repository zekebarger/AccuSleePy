// Reads the metadata of Parquet files. This is separate from recording.ts because the page also
// uses it, and doesn't need the code for decompressing data.
import { type FileMetaData, parquetMetadataAsync, parquetSchema } from 'hyparquet'

/** Check the contents of a file, since it might have the wrong extension. */
export async function isParquet(file: Blob): Promise<boolean> {
  return (await file.slice(0, 4).text()) === 'PAR1'
}

/** Let hyparquet read parts of a file. */
export const makeParquetBuffer = (file: Blob) => ({
  byteLength: file.size,
  slice: (start: number, end?: number) => file.slice(start, end).arrayBuffer(),
})

export interface ParquetHeader {
  metadata: FileMetaData
  columns: string[]
  nRows: number
}

/** Find out what's in a Parquet file, without reading any data. */
export async function readParquetHeader(file: Blob): Promise<ParquetHeader> {
  const metadata = await parquetMetadataAsync(makeParquetBuffer(file)).catch((error) => {
    console.error(error)
    throw new Error("This Parquet file can't be read. It might be damaged or incomplete.")
  })
  return {
    metadata,
    columns: parquetSchema(metadata).children.map((column) => column.element.name),
    nRows: Number(metadata.num_rows),
  }
}
