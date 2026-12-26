import { afterEach, expect, test, vi } from 'vitest'
import { LocalBackend } from '../../src/local/backend'
import { LabelSaver } from '../../src/save'

afterEach(() => vi.unstubAllGlobals())

const makeFile = (name: string) => ({
  id: name,
  name,
  location: `/${name}`,
  size: 0,
  lastModified: 0,
  exists: false,
})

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

  const onSaved = vi.fn()
  const saver = new LabelSaver('labels.csv', null, onSaved)
  const labels = Int8Array.of(1, -1)
  // the user cancels, then chooses a file, which is used again the next time
  expect(await saver.save(labels, null)).toBeNull()
  expect(onSaved).not.toHaveBeenCalled()
  const file = makeFile('other.csv')
  location = { id: 'abc', file }
  expect(await saver.save(labels, null)).toBe('Saved to other.csv')
  expect(await saver.save(labels, null)).toBe('Saved to other.csv')
  expect(saver.filename).toBe('other.csv')
  expect(onSaved).toHaveBeenCalledTimes(2)
  expect(onSaved.mock.lastCall![0].file).toEqual({ ...file, exists: true })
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
    if (path.endsWith('label-location'))
      return Response.json({ id: 'abc', file: makeFile('old.csv') })
    if (path.endsWith('choose-save-location'))
      return Response.json({ id: 'def', file: makeFile('new.csv') })
    if (path.endsWith('save/abc') && requests.length > 2) {
      return Response.json({ message: 'It was deleted' }, { status: 500 })
    }
    return Response.json(null)
  })

  const saver = new LabelSaver(
    'old.csv',
    await new LocalBackend().getLabelLocation(makeFile('old.csv')),
  )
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
