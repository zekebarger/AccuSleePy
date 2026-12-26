import { afterEach, expect, test, vi } from 'vitest'
import { LocalBackend } from '../../src/local/backend'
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

test('update the file that labels came from, but ask if that fails', async () => {
  vi.stubGlobal('window', {})
  vi.stubGlobal('accusleepyItems', {})
  const requests: string[] = []
  vi.stubGlobal('fetch', async (path: string) => {
    requests.push(path.replace('./api/', ''))
    if (path.endsWith('label-location')) return Response.json({ id: 'abc', name: 'old.csv' })
    if (path.endsWith('choose-save-location')) return Response.json({ id: 'def', name: 'new.csv' })
    if (path.endsWith('save/abc') && requests.length > 2) {
      return Response.json({ message: 'It was deleted' }, { status: 500 })
    }
    return Response.json(null)
  })

  const file = { id: '1', name: 'old.csv', location: '/old.csv', size: 1, lastModified: 0 }
  const saver = new LabelSaver('old.csv', await new LocalBackend().getLabelLocation(file))
  const labels = Int8Array.of(1)
  expect(saver.filename).toBe('old.csv')
  expect(await saver.save(labels, null)).toBe('Saved to old.csv')
  await expect(saver.save(labels, null)).rejects.toThrow('It was deleted')
  expect(await saver.save(labels, null)).toBe('Saved to new.csv')
  expect(requests).toEqual([
    'label-location',
    'save/abc',
    'save/abc',
    'choose-save-location',
    'save/def',
  ])
})
