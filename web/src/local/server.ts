// Sends requests to Python when the page is in the native window. The other half of this is in
// accusleepy/window/server.py.
import type { SaveLocation } from '../save'

declare global {
  /** Everything in storage. Python adds this to the page, so it only exists in the native window. */
  var accusleepyItems: Record<string, string> | undefined
}

/** Check whether the page is in the native window, instead of a browser. */
export const isLocal = (): boolean => globalThis.accusleepyItems !== undefined

/** A file that the user chose. Only Python can read it. */
export interface LocalFile {
  id: string
  name: string
  size: number
  /** in milliseconds since 1970 */
  lastModified: number
  /** which folder it's in, starting with the name of the one that the user chose */
  folder?: string
}

/** Send a request to Python, and get the response. */
export async function post(
  path: string,
  body: Blob | string,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await fetch(`./api/${path}`, { method: 'POST', body, signal }).catch((error) => {
    signal?.throwIfAborted()
    throw new Error('The app stopped responding. If this keeps happening, restart it.', {
      cause: error,
    })
  })
  if (response.ok) return response
  const { message } = await response.json().catch(() => ({}))
  throw new Error(message ?? `HTTP status ${response.status}`)
}

/** Ask Python to do something. This throws an error with a message for the user if it fails. */
export async function call<Output>(path: string, input: unknown = null): Promise<Output> {
  return (await post(path, JSON.stringify(input))).json()
}

/** Ask where to save a file. This returns null if the user cancels. */
export async function chooseLocalSaveLocation(suggestedName: string): Promise<SaveLocation | null> {
  const location = await call<{ id: string; name: string } | null>('choose-save-location', {
    suggestedName,
  })
  if (!location) return null
  return {
    name: location.name,
    write: async (contents) => void (await post(`save/${location.id}`, contents)),
  }
}

/**
 * Store something for next time, or delete it if the value is null.
 *
 * This waits for the response, so that nothing is lost if the window is about to close.
 */
export function storeItem(key: string, value: string | null): void {
  const request = new XMLHttpRequest()
  request.open('POST', './api/store', false)
  request.send(JSON.stringify({ key, value }))
  if (request.status !== 200) throw new Error("The settings couldn't be stored")
}
