// Sends requests to Python when the page is in the native window. The other half of this is in
// accusleepy/window/server.py.
import type { SaveLocation } from '../save'

declare global {
  /** Everything in storage. Python adds this to the page, so it only exists in the native window. */
  var accusleepyItems: Record<string, string> | undefined
  /** Contents of config.json, or null if it doesn't exist yet. Python adds this too. */
  var accusleepyConfig: string | null | undefined
  /** Version of the Python package. This is empty if it isn't installed. */
  var accusleepyVersion: string | undefined
}

/** Check whether the page is in the native window, instead of a browser. */
export const isLocal = (): boolean => globalThis.accusleepyItems !== undefined

/** A file that the user chose. Only Python can read it. */
export interface LocalFile {
  id: string
  name: string
  /** the full path. This is only for showing it to the user, since requests need the ID. */
  location: string
  size: number
  /** in milliseconds since 1970 */
  lastModified: number
  /** This is only here if it might not exist, like a file that we're going to create. */
  exists?: boolean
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

/** Ask Python for a file that we can write to, if there is one. */
async function getSaveLocation(path: string, input: unknown): Promise<SaveLocation | null> {
  const location = await call<{ id: string; file: LocalFile } | null>(path, input)
  if (!location) return null
  const { id, file } = location
  return {
    name: file.name,
    file,
    write: async (contents) => {
      await post(`save/${id}`, contents)
      file.exists = true
    },
  }
}

/** Ask where to save a file. This returns null if the user cancels. */
export const chooseLocalSaveLocation = (suggestedName: string): Promise<SaveLocation | null> =>
  getSaveLocation('choose-save-location', { suggestedName })

/** Get the location of a label file, or null if replacing it would delete something else. */
export const getLocalLabelLocation = ({ id }: LocalFile): Promise<SaveLocation | null> =>
  getSaveLocation('label-location', { id })

/** Send a request and wait for it, so that nothing is lost if the window is about to close. */
function postNow(path: string, input: unknown): void {
  const request = new XMLHttpRequest()
  request.open('POST', `./api/${path}`, false)
  request.send(JSON.stringify(input))
  if (request.status === 200) return
  let message = `HTTP status ${request.status}`
  try {
    message = JSON.parse(request.responseText).message ?? message
  } catch {
    // the response didn't come from our code
  }
  throw new Error(message)
}

/** Store something for next time, or delete it if the value is null. */
export const storeItem = (key: string, value: string | null): void =>
  postNow('store', { key, value })

/** Replace the settings in config.json, which the Qt interface uses too. */
export const storeLocalConfig = (text: string): void => postNow('store-config', { text })
