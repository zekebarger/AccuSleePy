import { afterEach, expect, test, vi } from 'vitest'
import { LabelSaver } from '../../src/save'

afterEach(() => vi.unstubAllGlobals())

test("use Python's dialog in the native window, even if the browser has its own", async () => {
  const showSaveFilePicker = vi.fn()
  vi.stubGlobal('window', { showSaveFilePicker })
  vi.stubGlobal('accusleepyItems', {})
  const requests: [string, unknown][] = []
  let location: object | null = null
  vi.stubGlobal('fetch', async (path: string, { body }: RequestInit) => {
    requests.push([path, body])
    return Response.json(path.endsWith('choose-save-location') ? location : null)
  })

  const saver = new LabelSaver('labels.csv')
  const labels = Int8Array.of(1, -1)
  // the user cancels, then chooses a file, which is used again the next time
  expect(await saver.save(labels, null)).toBeNull()
  location = { id: 'abc', name: 'other.csv' }
  expect(await saver.save(labels, null)).toBe('Saved to other.csv')
  expect(await saver.save(labels, null)).toBe('Saved to other.csv')
  expect(saver.filename).toBe('other.csv')
  const choose = ['./api/choose-save-location', '{"suggestedName":"labels.csv"}']
  const save = ['./api/save/abc', 'brain_state\n1\n-1\n']
  expect(requests).toEqual([choose, choose, save, save])
  expect(showSaveFilePicker).not.toHaveBeenCalled()
})
