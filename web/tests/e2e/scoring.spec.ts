import { readdir, readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import AxeBuilder from '@axe-core/playwright'
import { type Download, expect, type Page, test } from '@playwright/test'
import type { ScoringScreen } from '../../src/scoring'
import { makeEdf } from '../edf'

declare const window: Window & {
  accusleepy: { screen: ScoringScreen }
}

const SAMPLING_RATE = 250
const EPOCH_LENGTH = 2.5
const N_EPOCHS = 60

/** Create a recording with an amplitude that changes every 10 epochs. */
function makeRecording(columns = 'eeg,emg', amplitudes = [20, 100]): string {
  const lines = [columns]
  for (let i = 0; i < SAMPLING_RATE * EPOCH_LENGTH * N_EPOCHS; i++) {
    const time = i / SAMPLING_RATE
    const amplitude = amplitudes[Math.floor(time / EPOCH_LENGTH / 10) % amplitudes.length]
    const eeg = amplitude * Math.sin(2 * Math.PI * 6 * time) + 10 * Math.sin(i * i)
    const emg = amplitude * Math.sin(2 * Math.PI * 35 * time)
    lines.push(`${eeg.toFixed(4)},${emg.toFixed(4)}`)
  }
  return lines.join('\n')
}

const recording = { name: 'mouse.csv', mimeType: 'text/csv', buffer: Buffer.from(makeRecording()) }

function makeLabels(nEpochs: number) {
  const labels = Array.from({ length: nEpochs }, (_, i) => 1 + (Math.floor(i / 10) % 3))
  const contents = `brain_state\n${labels.join('\n')}\n`
  return { name: 'existing.csv', mimeType: 'text/csv', buffer: Buffer.from(contents) }
}

async function openRecording(
  page: Page,
  file: Parameters<ReturnType<Page['locator']>['setInputFiles']>[0] = recording,
  labels?: ReturnType<typeof makeLabels>,
  samplingRate = SAMPLING_RATE,
  epochLength = EPOCH_LENGTH,
): Promise<void> {
  // this gives us access to the state of the app
  await page.goto('./?performance')
  await page.locator('#recording').setInputFiles(file)
  if (labels) await page.locator('#labels').setInputFiles(labels)
  await page.locator('#sampling-rate').fill(String(samplingRate))
  await page.locator('#epoch-length').fill(String(epochLength))
  await page.getByRole('button', { name: 'View recording' }).click()
}

const fixture = fileURLToPath(new URL('../fixtures/snappy.parquet', import.meta.url))

/** Open a short recording. Unlike the others, it has the same date every time. */
async function openFixture(page: Page): Promise<void> {
  await openRecording(page, fixture, undefined, 200, 1)
  await expect(page.locator('#scoring')).toBeVisible()
}

/** Use the same method of saving in every browser. */
const disableFilePicker = (page: Page) =>
  page.addInitScript(() => {
    delete window.showSaveFilePicker
  })

async function save(page: Page): Promise<Download> {
  const downloadPromise = page.waitForEvent('download')
  await page.keyboard.press('ControlOrMeta+s')
  return downloadPromise
}

const readDownload = async (download: Download) => readFile(await download.path(), 'utf8')

/** Get a location in the upper plots, given how far across it is from 0 to 1. */
async function getOverviewPosition(page: Page, fraction: number) {
  const { x, y, width } = (await page.locator('#overlay').boundingBox())!
  // take the margins of the plots into account
  return { x: x + 88 + (width - 108) * fraction, y: y + 30 }
}

async function drag(page: Page, start: { x: number; y: number }, end: { x: number; y: number }) {
  await page.mouse.move(start.x, start.y)
  await page.mouse.down()
  await page.mouse.move((start.x + end.x) / 2, (start.y + end.y) / 2)
  await page.mouse.move(end.x, end.y)
  await page.mouse.up()
}

const getState = (page: Page) =>
  page.evaluate(() => {
    const { epoch, overview, detail, labels } = window.accusleepy.screen.state
    return { epoch, overview, detail, labels: [...labels] }
  })

test.beforeEach(async ({ page }) => {
  page.on('pageerror', (error) => {
    throw error
  })
})

test('label a recording and export the labels', async ({ page }) => {
  const origins = new Set<string>()
  page.on('request', (request) => {
    if (!/^(blob|data):/.test(request.url())) origins.add(new URL(request.url()).origin)
  })
  // use the same method of saving in every browser
  await page.addInitScript(() => delete window.showSaveFilePicker)

  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  expect((await getState(page)).labels).toHaveLength(N_EPOCHS)
  await page.keyboard.press('2')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('3')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('1')
  await page.keyboard.press('Backspace')
  await page.keyboard.press('9') // not a brain state
  await expect.poll(async () => (await getState(page)).epoch).toBe(2)
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')

  const downloadPromise = page.waitForEvent('download')
  await page.keyboard.press('ControlOrMeta+s')
  const download = await downloadPromise
  expect(download.suggestedFilename()).toBe('mouse_labels.csv')
  const expected = `brain_state\n2\n3\n${'-1\n'.repeat(N_EPOCHS - 2)}`
  expect(await readFile(await download.path(), 'utf8')).toBe(expected)
  await expect(page.locator('#save-status')).toHaveText('Exported a new copy')

  // everything should be loaded from the server that hosts the app
  expect([...origins]).toEqual([new URL(page.url()).origin])
})

test('navigate with the mouse', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const overlay = page.locator('#overlay')
  const box = (await overlay.boundingBox())!

  // the middle of the plots, taking their margins into account
  await overlay.click({ position: { x: 88 + (box.width - 108) / 2 + 2, y: 30 } })
  expect((await getState(page)).epoch).toBe(30)

  await page.mouse.wheel(0, -500)
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 12, right: 48 })
  await page.mouse.wheel(0, 5000)
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 0, right: 59 })

  await page.getByRole('button', { name: 'Zoom in' }).click()
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 3, right: 57 })
  await page.getByRole('button', { name: 'Zoom out' }).click()
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 0, right: 59 })
  for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Zoom in' }).click()
  await expect.poll(async () => (await getState(page)).overview.left).toBeGreaterThan(3)
  await page.getByRole('button', { name: 'Reset zoom' }).click()
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 0, right: 59 })
})

test('open a parquet file', async ({ page }) => {
  const file = fileURLToPath(new URL('../fixtures/snappy.parquet', import.meta.url))
  await openRecording(page, file, undefined, 200, 1)
  await expect(page.locator('#scoring')).toBeVisible()
  expect((await getState(page)).labels).toHaveLength(5)
})

test('resample when epochs have a fractional number of samples', async ({ page }) => {
  // 250.3 Hz * 2.5 sec = 625.75 samples
  await openRecording(page, recording, undefined, 250.3)
  await expect(page.locator('#scoring')).toBeVisible()
  expect((await getState(page)).labels).toHaveLength(N_EPOCHS)
})

/** Create an EDF file with different sampling rates, and an amplitude like makeRecording(). */
function makeEdfRecording(name = 'mouse.edf', annotation?: string) {
  const makeChannel = (label: string, samplingRate: number, frequency: number) => ({
    label,
    samplesPerRecord: samplingRate,
    getValue: (sample: number) =>
      Math.round(1000 * Math.sin((2 * Math.PI * frequency * sample) / samplingRate)),
  })
  const channels = [
    makeChannel('EOG', 100, 1),
    makeChannel('EEG frontal', 250, 6),
    makeChannel('EEG parietal', 250, 8),
    // 125 Hz * 2.5 sec = 312.5 samples, so this one has to be resampled
    makeChannel('EMG', 125, 35),
    makeChannel('Motion', 50, 1),
  ]
  const options = { type: 'EDF+C', getAnnotation: () => annotation }
  const buffer = Buffer.from(makeEdf(channels, N_EPOCHS * EPOCH_LENGTH, options))
  return { name, mimeType: 'application/octet-stream', buffer }
}

test('open an EDF file', async ({ page }) => {
  await disableFilePicker(page)
  await page.goto('./?performance')
  const eeg = page.locator('#open').getByLabel('EEG channel')
  const emg = page.locator('#open').getByLabel('EMG channel')
  const samplingRate = page.locator('#sampling-rate')
  await samplingRate.fill('500')
  await expect(eeg).toBeHidden()

  await page.locator('#recording').setInputFiles(makeEdfRecording())
  await expect(eeg.locator('option:checked')).toHaveText('EEG frontal (250 Hz, uV)')
  await expect(emg.locator('option:checked')).toHaveText('EMG (125 Hz, uV)')
  await expect(samplingRate).toBeHidden()
  const { violations } = await new AxeBuilder({ page }).analyze()
  expect(violations).toEqual([])

  // other files still need a sampling rate
  await page.locator('#recording').setInputFiles(recording)
  await expect(eeg).toBeHidden()
  await expect(samplingRate).toHaveValue('500')
  await expect(samplingRate).toBeEnabled()

  await page.locator('#recording').setInputFiles(makeEdfRecording())
  await eeg.selectOption({ label: 'EEG parietal (250 Hz, uV)' })
  await emg.selectOption({ label: 'EOG (100 Hz, uV)' })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(page.getByRole('alert')).toHaveText(/EMG sampling rate must be higher than 100 Hz/)
  await emg.selectOption({ label: 'EMG (125 Hz, uV)' })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(page.locator('#warnings')).toBeHidden()
  expect((await getState(page)).labels).toHaveLength(N_EPOCHS)
  // signals with the wrong lengths would cause an error when drawing the last epoch
  const end = await getOverviewPosition(page, 0.999)
  await page.mouse.click(end.x, end.y)
  await expect.poll(async () => (await getState(page)).epoch).toBe(N_EPOCHS - 1)
  await page.keyboard.press('2')
  expect((await save(page)).suggestedFilename()).toBe('mouse_labels.csv')

  await page.goto('./')
  await page.locator('#recording').setInputFiles(makeEdfRecording('other.edf'))
  await expect(eeg.locator('option:checked')).toHaveText('EEG parietal (250 Hz, uV)')
})

test('mention annotations in EDF files, unless there is a label file', async ({ page }) => {
  const file = makeEdfRecording('scored.edf', 'Sleep stage W')
  const warnings = page.locator('#warnings')
  for (const labels of [undefined, makeLabels(N_EPOCHS)]) {
    await page.goto('./?performance')
    await page.locator('#recording').setInputFiles(file)
    if (labels) await page.locator('#labels').setInputFiles(labels)
    await page.getByRole('button', { name: 'View recording' }).click()
    await expect(page.locator('#scoring')).toBeVisible()
    if (labels) await expect(warnings).toBeHidden()
    else await expect(warnings).toContainText("contains annotations, which can't be imported")
  }
})

test('require channels to be selected if their names are unclear', async ({ page }) => {
  await page.goto('./')
  const getValue = (sample: number) => sample % 100
  const channels = [
    { label: 'C3-A2', samplesPerRecord: 250, getValue },
    { label: 'EMG', samplesPerRecord: 250, getValue },
  ]
  const buffer = Buffer.from(makeEdf(channels, 150))
  await page
    .locator('#recording')
    .setInputFiles({ name: 'a.edf', mimeType: 'application/octet-stream', buffer })
  const eeg = page.locator('#open').getByLabel('EEG channel')
  await expect(eeg.locator('option:checked')).toHaveText('Choose a channel')
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(eeg).toBeFocused()
  await expect(page.locator('#progress')).toBeHidden()
  await eeg.selectOption({ index: 1 })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
})

test('correct labels that are off by one epoch', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS - 1))
  await expect(page.locator('#warnings')).toHaveText(/An undefined epoch was added/)
  await page.getByRole('button', { name: 'OK' }).click()
  await expect(page.locator('#warnings')).toBeHidden()
  expect((await getState(page)).labels.slice(-2)).toEqual([3, -1])
})

test('explain errors, then try again', async ({ page }) => {
  await openRecording(page, recording, makeLabels(50))
  const error = page.getByRole('alert')
  await expect(error).toHaveText(/label file has 50 epochs, but the recording has 60/)

  await page.locator('#labels').setInputFiles({
    name: 'labels.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(`brain_state\n${'1\n'.repeat(N_EPOCHS - 1)}7\n`),
  })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(error).toHaveText(/contains 7, which isn't one of your brain states/)

  await page.locator('#labels').setInputFiles([])
  await page.locator('#sampling-rate').fill('90')
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(error).toHaveText(/must be higher than 100 Hz/)

  await page.locator('#recording').setInputFiles({
    name: 'bad.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(makeRecording('a,b')),
  })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(error).toHaveText(/no "eeg" column in this file. It contains: "a", "b"/)

  await page.locator('#recording').setInputFiles(recording)
  await page.locator('#sampling-rate').fill(String(SAMPLING_RATE))
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
})

test('save to the same file repeatedly', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'other browsers can only download files')
  // a browser-managed file has the same interface as one chosen by the user
  await page.addInitScript(() => {
    let count = 0
    window.showSaveFilePicker = async ({ suggestedName }) => {
      if (++count > 1) throw new Error('The file should only be chosen once')
      const directory = await navigator.storage.getDirectory()
      return directory.getFileHandle(suggestedName, { create: true })
    }
  })
  const readSaved = () =>
    page.evaluate(async () => {
      const directory = await navigator.storage.getDirectory()
      return (await (await directory.getFileHandle('existing.csv')).getFile()).text()
    })

  const labels = makeLabels(N_EPOCHS)
  await openRecording(page, recording, labels)
  await expect(page.locator('#scoring')).toBeVisible()
  const status = page.locator('#save-status')
  await page.getByRole('button', { name: 'Save labels' }).click()
  await expect(status).toHaveText('Saved to existing.csv')
  expect(await readSaved()).toBe(labels.buffer.toString())

  await page.keyboard.press('3')
  await expect(status).toHaveText('Unsaved changes')
  await page.keyboard.press('ControlOrMeta+s')
  await expect(status).toHaveText('Saved to existing.csv')
  expect(await readSaved()).toBe(labels.buffer.toString().replace('\n1\n', '\n3\n'))
})

test('choose another file if saving fails', async ({ page }) => {
  await page.addInitScript(() => {
    let count = 0
    window.showSaveFilePicker = async () => {
      const name = `${++count}.csv`
      const createWritable = async () => {
        if (count === 1) throw new DOMException('The file is gone', 'NotFoundError')
        return { write: async () => {}, close: async () => {} }
      }
      return { name, createWritable } as unknown as FileSystemFileHandle
    }
  })
  await openFixture(page)
  const status = page.locator('#save-status')
  // press both keys before the next frame is drawn, which shouldn't hide the error
  await page.evaluate(() => {
    for (const init of [{ key: '2' }, { key: 's', ctrlKey: true }]) {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { ...init, bubbles: true }))
    }
  })
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(2)
  await page.waitForTimeout(200)
  await expect(status).toHaveText("Couldn't save: The file is gone")
  await expect(page.locator('#recording-name')).toHaveText('snappy.parquet')
  await expect(page.locator('#label-name')).toHaveText('New labels')
  await page.keyboard.press('ControlOrMeta+s')
  await expect(status).toHaveText('Saved to 2.csv')
  await expect(page.locator('#label-name')).toHaveText('2.csv')
  // the second file works, so keep using it
  await page.keyboard.press('3')
  await expect(status).toHaveText('Unsaved changes')
  await page.keyboard.press('ControlOrMeta+s')
  await expect(status).toHaveText('Saved to 2.csv')
})

test('confirm a save that happens right after a change', async ({ page }) => {
  await disableFilePicker(page)
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  // press both keys before the next frame is drawn
  await page.evaluate(() => {
    for (const init of [{ key: '1' }, { key: 's', ctrlKey: true }]) {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { ...init, bubbles: true }))
    }
  })
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(1)
  await page.waitForTimeout(200)
  await expect(page.locator('#save-status')).toHaveText('Exported a new copy')
})

test('explain that labels are exported if files cannot be changed', async ({ page }) => {
  await disableFilePicker(page)
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(page.locator('#export-notice')).toBeHidden()
  await expect(page.locator('#save')).toHaveText('Export labels')
  await expect(page.locator('#label-name')).toHaveText('existing.csv')
  await save(page)
  await expect(page.locator('#export-notice')).toContainText('is still the same')
  await page.locator('#export-notice').getByRole('button', { name: 'OK' }).click()
  await expect(page.locator('#export-notice')).toBeHidden()
})

test('only mention exporting in browsers that need it', async ({ page, browserName }) => {
  await page.goto('./')
  await expect(page.locator('#open h1')).toBeVisible()
  const notice = page.locator('#copies-only')
  await expect(notice).toBeVisible({ visible: browserName !== 'chromium' })
})

test('undo and redo', async ({ page }) => {
  await openFixture(page)
  const getLabels = async () => (await getState(page)).labels
  await page.keyboard.press('1')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('2')
  await expect.poll(getLabels).toEqual([1, 2, -1, -1, -1])
  await page.keyboard.press('ControlOrMeta+z')
  await expect.poll(getLabels).toEqual([1, -1, -1, -1, -1])
  await page.getByRole('button', { name: 'Undo' }).click()
  await expect.poll(getLabels).toEqual([-1, -1, -1, -1, -1])
  await expect(page.locator('#save-status')).toHaveText('')
  await page.keyboard.press('ControlOrMeta+y')
  await page.keyboard.press('ControlOrMeta+Shift+z')
  await expect.poll(getLabels).toEqual([1, 2, -1, -1, -1])
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')
})

test('label a range of epochs', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  const start = await getOverviewPosition(page, 10.5 / 60)
  const end = await getOverviewPosition(page, 19.5 / 60)
  const message = page.locator('#message')

  // cancel before dragging, then during a drag
  await page.keyboard.press('Shift+Digit2')
  await expect(message).toContainText('label epochs as Wake')
  await page.keyboard.press('Escape')
  await expect(message).toBeHidden()
  await page.keyboard.press('Shift+Digit2')
  await page.mouse.move(start.x, start.y)
  await page.mouse.down()
  await page.mouse.move(end.x, end.y)
  await page.keyboard.press('Escape')
  await page.mouse.up()
  expect((await getState(page)).labels.every((label) => label === -1)).toBe(true)

  // drag in either direction
  await page.keyboard.press('Shift+Digit2')
  await drag(page, end, start)
  await expect(message).toBeHidden()
  const { labels, epoch } = await getState(page)
  expect(labels.map((label, i) => (label === 2 ? i : -1)).filter((i) => i >= 0)).toEqual(
    Array.from({ length: 10 }, (_, i) => 10 + i),
  )
  expect(epoch).toBe(0)

  // clicking goes back to moving between epochs
  await page.mouse.click(start.x, start.y)
  expect((await getState(page)).epoch).toBe(10)

  // dragging past the edge includes the last epoch
  await page.keyboard.press('Shift+Backspace')
  await drag(page, start, { x: page.viewportSize()!.width - 2, y: end.y })
  expect((await getState(page)).labels.every((label) => label === -1)).toBe(true)
})

test('label a range of epochs, starting from the zoom buttons', async ({ page }) => {
  await openRecording(page)
  const zoomIn = page.getByRole('button', { name: 'Zoom in' })
  await expect(zoomIn).toBeVisible()
  const { x, y, width, height } = (await zoomIn.boundingBox())!
  const end = await getOverviewPosition(page, 4.5 / 60)
  await page.keyboard.press('Shift+Digit2')
  await drag(page, { x: x + width / 2, y: y + height / 2 }, end)
  await expect(page.locator('#message')).toBeHidden()
  const { labels } = await getState(page)
  expect(labels.map((label, i) => (label === 2 ? i : -1)).filter((i) => i >= 0)).toEqual([
    0, 1, 2, 3, 4,
  ])
  await expect(zoomIn).toBeVisible()
})

test('move the plots while labeling a range', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  const start = await getOverviewPosition(page, 10.5 / 60)
  await page.keyboard.press('Shift+Digit2')
  await page.mouse.move(start.x, start.y)
  await page.mouse.down()
  for (let i = 0; i < 3; i++) await page.keyboard.press('+')
  const { left, right } = (await getState(page)).overview
  expect([left, right]).toEqual([0, 44])
  const end = await getOverviewPosition(page, 20.5 / 45)
  await page.mouse.move(end.x, end.y)
  await page.mouse.up()
  const { labels } = await getState(page)
  expect(labels.map((label, i) => (label === 2 ? i : -1)).filter((i) => i >= 0)).toEqual(
    Array.from({ length: 11 }, (_, i) => 10 + i),
  )
})

test('only redraw the lower plots when they change', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  await page.evaluate(async () => {
    // The performance statistics appear after a delay. This takes up space,
    // which resizes the plots, so they'd have to be redrawn.
    document.getElementById('performance')!.style.display = 'none'
    for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame)

    const counts: Record<string, number> = { detail: 0, overlay: 0 }
    const { clearRect } = CanvasRenderingContext2D.prototype
    CanvasRenderingContext2D.prototype.clearRect = function (...args) {
      counts[this.canvas.id]++
      clearRect.apply(this, args)
    }
    Object.assign(window, { counts })
  })
  const getCounts = () =>
    page.evaluate(() => (window as unknown as { counts: Record<string, number> }).counts)
  const start = await getOverviewPosition(page, 0.2)
  await page.mouse.move(start.x, start.y)
  await page.mouse.move(start.x + 50, start.y)
  await expect.poll(async () => (await getCounts()).overlay).toBeGreaterThan(0)
  expect((await getCounts()).detail).toBe(0)

  // each of these affects how they look
  const larger = page.locator('[data-action=eeg-larger]')
  for (const change of [
    () => page.keyboard.press('ArrowRight'),
    () => page.keyboard.press('2'),
    () => larger.dispatchEvent('click'),
    () => page.locator('#boundaries').dispatchEvent('change'),
    () =>
      page.locator('#epochs-shown').evaluate((input: HTMLInputElement) => {
        input.value = '7'
        input.dispatchEvent(new Event('change'))
      }),
  ]) {
    const { detail } = await getCounts()
    await change()
    await expect.poll(async () => (await getCounts()).detail).toBeGreaterThan(detail)
  }
})

test('use the space bar after closing a dialog', async ({ page }) => {
  await disableFilePicker(page)
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const getEpoch = async () => (await getState(page)).epoch

  await page.locator('#scoring').getByRole('button', { name: 'Guide' }).click()
  const guide = page.getByRole('dialog', { name: 'Manual scoring guide' })
  await guide.getByRole('button', { name: 'Close' }).click()
  await page.keyboard.press('Space')
  await expect.poll(getEpoch).toBe(10)
  await expect(guide).toBeHidden()

  await page.keyboard.press('1')
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await page.getByRole('button', { name: 'Keep scoring' }).click()
  await page.keyboard.press('Space')
  await expect.poll(getEpoch).toBe(11)
  await expect(page.locator('#confirm-close')).toBeHidden()
})

test('show whether boundaries are visible after going back', async ({ page }) => {
  await openFixture(page)
  await page.getByRole('button', { name: 'Options' }).click()
  await page.locator('#boundaries').check()
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await expect(page.locator('#open')).toBeVisible()
  // Don't use openFixture(), since loading the page again would hide the problem
  await page.locator('#recording').setInputFiles(fixture)
  await page.locator('#sampling-rate').fill('200')
  await page.locator('#epoch-length').fill('1')
  await page.locator('#open').getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(page.locator('#boundaries')).not.toBeChecked()
})

test('jump between labels', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const getEpoch = async () => (await getState(page)).epoch
  await page.keyboard.press('Space')
  await expect.poll(getEpoch).toBe(10)
  await page.keyboard.press('Shift+ArrowRight')
  await expect.poll(getEpoch).toBe(20)
  await page.keyboard.press('Shift+ArrowLeft')
  await expect.poll(getEpoch).toBe(19)
  await page.keyboard.press('u')
  await expect(page.locator('#message')).toHaveText('There are no later undefined epochs')

  await page.keyboard.press('Backspace')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('ControlOrMeta+ArrowLeft')
  await expect.poll(getEpoch).toBe(19)

  // the space bar shouldn't press a button that was clicked earlier
  await page.getByRole('button', { name: 'Undo' }).click()
  await page.keyboard.press('Space')
  await expect.poll(getEpoch).toBe(20)
  expect((await getState(page)).labels[19]).toBe(2)
})

test('adjust the plots', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  // measurements below the plots could change the size of the plots
  await page.addStyleTag({ content: '#performance { display: none }' })
  // the plots are resized in the next frame
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  )
  /** Remember what a canvas looks like. */
  const remember = (id: string) =>
    page.locator(id).evaluate((canvas: HTMLCanvasElement) => {
      const { data } = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height)
      Object.assign(canvas, { remembered: data })
    })
  /** Check whether it looks different now. Antialiasing isn't always identical in WebKit. */
  const hasChanged = (id: string) =>
    page.locator(id).evaluate((canvas: HTMLCanvasElement & { remembered?: Uint8ClampedArray }) => {
      const { data } = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height)
      const before = canvas.remembered!
      if (data.length !== before.length) throw new Error('The canvas has a different size')
      let count = 0
      for (let i = 0; i < data.length; i++) if (Math.abs(data[i] - before[i]) > 32) count++
      return count > 100
    })
  const { x, y, width, height } = (await page.locator('#detail').boundingBox())!
  await remember('#detail')
  const eeg = { x: x + width / 2, y: y + height * 0.2 }

  await drag(page, eeg, { x: eeg.x, y: eeg.y + 30 })
  await expect.poll(() => hasChanged('#detail')).toBe(true)
  await page.mouse.dblclick(eeg.x, eeg.y)
  await expect.poll(() => hasChanged('#detail')).toBe(false)

  await page.mouse.wheel(0, -200)
  await expect.poll(() => hasChanged('#detail')).toBe(true)
  await page.mouse.dblclick(eeg.x, eeg.y)
  await expect.poll(() => hasChanged('#detail')).toBe(false)

  // the buttons should be on top of the signal that they change
  const middle = y + height * 0.3
  for (const [name, isAbove] of [
    ['EEG', true],
    ['EMG', false],
  ] as const) {
    await page.mouse.move(eeg.x, isAbove ? eeg.y : y + height * 0.6)
    const larger = page.getByRole('button', { name: `Larger ${name}` })
    expect((await larger.boundingBox())!.y < middle).toBe(isAbove)
    for (let i = 0; i < 3; i++) await larger.click()
    await expect.poll(() => hasChanged('#detail')).toBe(true)
    for (let i = 0; i < 3; i++) await page.getByRole('button', { name: `Smaller ${name}` }).click()
    await expect.poll(() => hasChanged('#detail')).toBe(false)
    await larger.click()
    await larger.click()
    await expect.poll(() => hasChanged('#detail')).toBe(true)
    await page.getByRole('button', { name: `Reset ${name}` }).click()
    await expect.poll(() => hasChanged('#detail')).toBe(false)
  }

  await page.mouse.click(eeg.x, eeg.y, { button: 'right' })
  await expect.poll(() => hasChanged('#detail')).toBe(true)
  await expect(page.locator('#boundaries')).toBeChecked()

  await remember('#overview')
  const overview = (await page.locator('#overlay').boundingBox())!
  await page.mouse.move(overview.x + overview.width / 2, overview.y + overview.height * 0.45)
  await page.getByRole('button', { name: 'Brighter' }).click()
  await expect.poll(() => hasChanged('#overview')).toBe(true)
  await page.getByRole('button', { name: 'Reset brightness' }).click()
  await expect.poll(() => hasChanged('#overview')).toBe(false)

  await page.getByRole('button', { name: 'Options' }).click()
  for (const [name, original, other] of [
    ['Spectrogram range:', '30 Hz', '64 Hz'],
    ['Spectrogram scale:', 'Linear', 'Log'],
  ]) {
    const group = page.getByRole('radiogroup', { name })
    await expect(group.getByRole('radio', { name: original })).toBeChecked()
    await group.getByText(other).click()
    await expect.poll(() => hasChanged('#overview')).toBe(true)
    await group.getByText(original).click()
    await expect.poll(() => hasChanged('#overview')).toBe(false)
  }
  // after using the mouse, the arrow keys should move between epochs
  await page.keyboard.press('ArrowRight')
  await expect.poll(async () => (await getState(page)).epoch).toBe(1)
  await page.keyboard.press('ArrowLeft')
  await expect.poll(async () => (await getState(page)).epoch).toBe(0)
  // but if the radio buttons are focused, the keys should choose one
  const logScale = page.getByRole('radio', { name: 'Log' })
  await page.getByRole('radio', { name: 'Linear' }).focus()
  await page.keyboard.press('ArrowRight')
  await expect(logScale).toBeChecked()
  expect((await getState(page)).epoch).toBe(0)
  await page.locator('#autoscroll').check()
  await page.keyboard.press('Escape')
  await expect(page.locator('#options')).toBeHidden()
  await page.keyboard.press('1')
  await expect.poll(async () => (await getState(page)).epoch).toBe(1)
})

test('change the number of epochs in the lower plots', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  const input = page.getByRole('spinbutton', { name: 'Epochs in the lower plots' })
  const getCount = async () => {
    const { left, right } = (await getState(page)).detail
    return right - left + 1
  }
  const expectCount = async (count: number) => {
    await expect(input).toHaveValue(String(count))
    await expect.poll(getCount).toBe(count)
  }
  await expectCount(5)

  // typing shouldn't label anything, or change the plots before it's finished
  await input.click()
  await input.selectText()
  await page.keyboard.type('15')
  expect(await getCount()).toBe(5)
  await page.keyboard.press('Enter')
  await expectCount(15)
  await expect(input).not.toBeFocused()
  expect((await getState(page)).labels).toEqual(Array(N_EPOCHS).fill(-1))

  // the arrow keys can be used repeatedly
  await input.focus()
  await page.keyboard.press('ArrowUp')
  await page.keyboard.press('ArrowUp')
  await expectCount(19)
  await expect(input).toBeFocused()

  // even numbers, then ones that are too small, too large, or missing
  for (const [text, count] of [
    ['8', 9],
    ['1', 3],
    ['500', N_EPOCHS],
    ['', N_EPOCHS],
  ] as const) {
    await input.fill(text)
    await input.press('Enter')
    await expectCount(count)
  }
  await input.fill('7')
  await input.press('Escape')
  await expectCount(N_EPOCHS)

  // the arrows in the field, which are on its right side
  await input.fill('5')
  await input.press('Enter')
  const { width, height } = (await input.boundingBox())!
  await input.hover()
  await input.click({ position: { x: width - 11, y: height / 2 - 5 } })
  await expectCount(7)
  await expect(input).not.toBeFocused()
  await page.keyboard.press('2')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(2)
  await expectCount(7)

  // the down arrow shouldn't keep the focus, even if the number is already as low as possible
  await input.fill('3')
  await input.press('Enter')
  await expectCount(3)
  await input.hover()
  await input.click({ position: { x: width - 11, y: height / 2 + 5 } })
  await expect(input).not.toBeFocused()
  await expectCount(3)
  await page.keyboard.press('3')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(3)
  await expectCount(3)
})

test('keep confidence scores', async ({ page }) => {
  await disableFilePicker(page)
  const rows = Array.from({ length: N_EPOCHS }, (_, i) => [1, (i + 1) / 64])
  const format = () =>
    `brain_state,confidence_score\n${rows.map((row) => row.join(',')).join('\n')}\n`
  await openRecording(page, recording, {
    name: 'scored.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(format()),
  })
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(page.locator('#warnings')).toBeHidden()
  await page.keyboard.press('3')
  rows[0][0] = 3
  expect(await readDownload(await save(page))).toBe(format())
})

test('show confidence scores', async ({ page }) => {
  // the last epoch doesn't have a score
  const scores = Array.from({ length: N_EPOCHS }, (_, i) => (i === N_EPOCHS - 1 ? '' : i / 100))
  await openRecording(page, recording, {
    name: 'scored.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(
      `brain_state,confidence_score\n${scores.map((s) => `1,${s}`).join('\n')}\n`,
    ),
  })
  await expect(page.locator('#scoring')).toBeVisible()
  const score = page.locator('#confidence-score')
  await expect(score).toBeHidden()
  const { x: left } = await getOverviewPosition(page, 0)
  const { x: right } = await getOverviewPosition(page, 1)
  const { y } = (await page.locator('#overlay').boundingBox())!
  const hover = (epoch: number, offset = 15) =>
    page.mouse.move(left + ((right - left) * (epoch + 0.5)) / N_EPOCHS, y + offset)

  await hover(25)
  await expect(score).toHaveText('0.25')
  await hover(N_EPOCHS - 2)
  await expect(score).toHaveText('0.58')
  // it shouldn't go past the edge
  const box = (await score.boundingBox())!
  expect(box.x + box.width).toBeLessThan(right)
  await hover(N_EPOCHS - 1)
  await expect(score).toHaveText('No score')

  // only this plot has one
  await hover(25, 60)
  await expect(score).toBeHidden()
  await hover(25)
  await expect(score).toBeVisible()
  await page.mouse.move(left - 20, y + 15)
  await expect(score).toBeHidden()
})

test('limit the spectrogram to frequencies in the recording', async ({ page }) => {
  await openRecording(page, recording, undefined, 110, EPOCH_LENGTH)
  await expect(page.locator('#scoring')).toBeVisible()
  await page.getByRole('button', { name: 'Options' }).click()
  await expect(page.getByRole('radio', { name: '55 Hz' })).toBeVisible()
})

test('show the spectrogram when there are multiple epochs per pixel', async ({ page }) => {
  await page.setViewportSize({ width: 600, height: 700 })
  await openRecording(page, recording, undefined, 120, 0.15)
  await expect(page.locator('#scoring')).toBeVisible()
  const { epochsPerPixel, nColors } = await page
    .locator('#overview')
    .evaluate((canvas: HTMLCanvasElement) => {
      const { width, height } = canvas
      // most of the spectrogram, without the axes
      const rect = [width * 0.3, height * 0.3, width * 0.6, height * 0.33].map(Math.round)
      const [x, y, w, h] = rect
      const { data } = canvas.getContext('2d')!.getImageData(x, y, w, h)
      // take the margins of the plots into account
      const plotWidth = (canvas.clientWidth - 108) * devicePixelRatio
      return {
        epochsPerPixel: window.accusleepy.screen.state.nEpochs / plotWidth,
        nColors: new Set(new Uint32Array(data.buffer)).size,
      }
    })
  expect(epochsPerPixel).toBeGreaterThan(2)
  expect(nColors).toBeGreaterThan(50)
})

test('only show buttons on the plot that the mouse is over', async ({ page }) => {
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  const plots = ['spectrogram', 'eeg', 'emg']
  const expectVisible = async (expected: string | null) => {
    for (const plot of plots) {
      const opacity = plot === expected ? '1' : '0'
      await expect(page.locator(`#${plot}-controls`)).toHaveCSS('opacity', opacity)
    }
  }
  await page.mouse.move(5, 5)
  await expectVisible(null)

  // start from the buttons, since they shouldn't disappear when the mouse is over them
  for (const plot of plots) {
    const box = (await page.locator(`#${plot}-controls`).boundingBox())!
    await page.mouse.move(box.x + 5, box.y + 5)
    await expectVisible(plot)
    await page.mouse.move(box.x - 300, box.y + 20)
    await expectVisible(plot)
  }
  // brain states, then the space to the left of the plots
  const { x, y } = await getOverviewPosition(page, 0.5)
  await page.mouse.move(x, y)
  await expectVisible(null)
  const spectrogram = (await page.locator('#spectrogram-controls').boundingBox())!
  await page.mouse.move((await page.locator('#overlay').boundingBox())!.x + 20, spectrogram.y)
  await expectVisible(null)

  // they shouldn't be in the way when labeling a range of epochs
  await page.mouse.move(spectrogram.x - 300, spectrogram.y + 20)
  await page.keyboard.press('Shift+Digit2')
  await expect(page.locator('#spectrogram-controls')).toBeHidden()
  await page.keyboard.press('Escape')
  await expectVisible('spectrogram')

  await page.mouse.move(5, 5)
  await expectVisible(null)
  await page.locator('#emg-controls button').first().focus()
  await expectVisible('emg')
})

test('dismiss the welcome message', async ({ page }) => {
  await page.goto('./')
  const welcome = page.locator('#welcome')
  await expect(welcome).toBeVisible()
  await welcome.getByRole('button', { name: 'Dismiss' }).click()
  await expect(welcome).toBeHidden()
  await page.reload()
  await expect(page.locator('#epoch-length')).toHaveValue('2.5') // set after the page loads
  await expect(welcome).toBeHidden()
})

test('hide the shortcuts below the plots', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  const hints = page.locator('#hints')
  await expect(hints).toBeVisible()
  const getHeight = async () => (await page.locator('#detail').boundingBox())!.height
  const height = await getHeight()
  await hints.getByRole('button', { name: 'Dismiss' }).click()
  await expect(hints).toBeHidden()
  // the plots should use the space
  expect(await getHeight()).toBeGreaterThan(height)
  // the space bar shouldn't press the button again
  await page.keyboard.press('Space')
  await expect.poll(async () => (await getState(page)).epoch).toBe(10)

  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(hints).toBeHidden()
})

test('change the heights of the plots', async ({ page }) => {
  await openRecording(page)
  const handle = page.locator('#splitter')
  await expect(handle).toBeVisible()
  // measurements below the plots could change their size
  await page.addStyleTag({ content: '#performance { display: none }' })
  const getHeights = () =>
    page.evaluate(() =>
      ['overview', 'detail'].map((id) => document.getElementById(id)!.clientHeight),
    )
  const dragHandle = async (distance: number) => {
    const { x, y, width, height } = (await handle.boundingBox())!
    const start = { x: x + width / 2, y: y + height / 2 }
    await drag(page, start, { x: start.x, y: start.y + distance })
  }
  /** Check the change in height, which is rounded to the nearest pixel. */
  const expectChange = async (before: number[], change: number) => {
    const after = await getHeights()
    expect(Math.abs(after[0] - before[0] - change)).toBeLessThanOrEqual(2)
    expect(Math.abs(after[1] - before[1] + change)).toBeLessThanOrEqual(2)
  }

  const original = await getHeights()
  await dragHandle(-60)
  await expectChange(original, -60)
  // the plots should be redrawn at their new size
  await expect
    .poll(() =>
      page.locator('#detail').evaluate((canvas: HTMLCanvasElement) => {
        return canvas.height === Math.round(canvas.clientHeight * devicePixelRatio)
      }),
    )
    .toBe(true)

  // both of them should stay visible
  await dragHandle(-1000)
  expect((await getHeights())[0]).toBeGreaterThan(150)
  await dragHandle(1000)
  expect((await getHeights())[1]).toBeGreaterThan(110)

  // shortcuts still work
  await page.keyboard.press('ArrowRight')
  await expect.poll(async () => (await getState(page)).epoch).toBe(1)
})

test('close the guide by clicking outside of it', async ({ page }) => {
  await page.goto('./')
  const guide = page.locator('#guide')
  await page.getByRole('button', { name: 'Guide' }).click()
  await expect(guide).toBeVisible()
  const { x, y, height } = (await guide.boundingBox())!
  const inside = { x: x + 10, y: y + height / 2 }
  const outside = { x: x - 40, y: y + height / 2 }

  await page.mouse.click(inside.x, inside.y)
  await drag(page, inside, outside) // like selecting text
  await expect(guide).toBeVisible()
  await page.mouse.click(outside.x, outside.y)
  await expect(guide).toBeHidden()
})

test('show a different guide on each screen', async ({ page }) => {
  await disableFilePicker(page)
  await page.goto('./')
  const mainGuide = page.getByRole('dialog', { name: 'Guide', exact: true })
  const scoringGuide = page.getByRole('dialog', { name: 'Manual scoring guide' })
  const [start, training] = ['Opening a recording', 'Training a model'].map((name) =>
    mainGuide.getByRole('heading', { name }),
  )
  const openGuide = () => page.getByRole('button', { name: 'Guide' }).click()

  await openGuide()
  await expect(start).toBeInViewport()
  await expect(scoringGuide).toBeHidden()
  await mainGuide.getByRole('button', { name: 'Close' }).click()

  // this starts at the section about training
  await page.getByRole('button', { name: 'Train a model' }).click()
  await openGuide()
  await expect(training).toBeInViewport()
  await expect(start).not.toBeInViewport()
  await mainGuide.getByRole('button', { name: 'Close' }).click()

  await openRecording(page, recording)
  await expect(page.locator('#scoring')).toBeVisible()
  await openGuide()
  await expect(scoringGuide.getByRole('heading', { name: 'Shortcuts' })).toBeVisible()
  await expect(mainGuide).toBeHidden()
})

/** Choose which group of settings to display. */
async function selectSettings(page: Page, group: string): Promise<void> {
  const list = page.getByRole('listbox', { name: 'Groups of settings' })
  await list.getByRole('option', { name: group }).click()
  await expect(page.locator('#settings').getByRole('region', { name: group })).toBeVisible()
}

test('keep the epoch length when other settings change', async ({ page }) => {
  await page.goto('./')
  const epochLength = page.locator('#epoch-length')
  await epochLength.fill('4')
  await page.getByRole('button', { name: 'Settings' }).click()
  await page.locator('#default-epochs-shown').fill('7')
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(page.locator('#settings')).toBeHidden()
  await expect(epochLength).toHaveValue('4')
})

test('try to load Python again if it fails', async ({ page }) => {
  let fail = true
  await page.route('**/pyodide/*.whl', (route) => (fail ? route.abort() : route.continue()))
  await openRecording(page, fixture, undefined, 200, 1)
  await expect(page.locator('#error')).toContainText("Python couldn't be loaded")
  fail = false
  await page.locator('#open').getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
})

test('change, import, and export settings', async ({ page }) => {
  await page.goto('./')
  await page.getByRole('button', { name: 'Settings' }).click()
  await selectSettings(page, 'Brain states')
  await page.getByLabel('Use brain state 0').check()
  await page.getByLabel('Name of brain state 0').fill('REM')
  // an error shows the group it's about
  await selectSettings(page, 'Training')
  await expect(page.getByLabel('Name of brain state 0')).toBeHidden()
  await page.getByRole('button', { name: 'Save settings' }).click()
  const error = page.locator('#settings [role=alert]')
  await expect(error).toHaveText('Each brain state needs a different name')
  await expect(page.getByLabel('Name of brain state 0')).toBeVisible()
  // the header stays in place when the settings are scrolled
  const viewport = page.viewportSize()!
  await page.setViewportSize({ width: 1280, height: 400 })
  await page.locator('#frequency-total').scrollIntoViewIfNeeded()
  await expect(page.getByRole('button', { name: 'Export' })).not.toBeInViewport()
  await expect(page.getByRole('button', { name: 'Save settings' })).toBeInViewport({ ratio: 1 })
  await expect(page.getByRole('button', { name: 'Cancel' })).toBeInViewport({ ratio: 1 })
  await expect(error).toBeInViewport({ ratio: 1 })
  await page.setViewportSize(viewport)
  await page.getByLabel('Name of brain state 0').fill('Artifact')
  await selectSettings(page, 'General')
  await page.locator('#default-epoch-length').fill('5')
  await selectSettings(page, 'Automatic scoring')
  await page.locator('#default-min-bout-length').fill('20')
  await page.locator('#default-only-undefined').check()
  await page.locator('#default-include-confidence').uncheck()
  await selectSettings(page, 'Training')
  await page.locator('#learning-rate').fill('0')
  await selectSettings(page, 'EMG filter')
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(error).toHaveText('The learning rate must be between 0 and 100')
  await page.locator('#learning-rate').fill('0.01')
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(page.locator('#settings')).toBeHidden()
  await expect(page.locator('#epoch-length')).toHaveValue('5')

  // these are still there after the page is reloaded
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  await page.keyboard.press('0')
  await expect(page.locator('#announcement')).toHaveText('Epoch 1, Artifact')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(0)
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')
  await expect(page.locator('#min-bout-length')).toHaveValue('20')
  await expect(page.locator('#only-undefined')).toBeChecked()
  await expect(page.locator('#include-confidence')).not.toBeChecked()

  // this shouldn't also show the browser's warning, which Playwright would cancel
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Go back without saving?' })
  await dialog.getByRole('button', { name: 'Keep scoring' }).click()
  await expect(dialog).toBeHidden()
  await expect(page.locator('#scoring')).toBeVisible()
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await dialog.getByRole('button', { name: 'Go back without saving' }).click()
  await expect(page.locator('#open')).toBeVisible()

  await page.getByRole('button', { name: 'Settings' }).click()
  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export' }).click()
  const download = await downloadPromise
  expect(download.suggestedFilename()).toBe('config.json')
  const exported = JSON.parse(await readDownload(download))
  expect(exported.brain_states.map((state: { name: string }) => state.name)).toEqual([
    'Artifact',
    'REM',
    'Wake',
    'NREM',
  ])
  expect(exported.hyperparameters).toEqual({
    batch_size: 64,
    learning_rate: 0.01,
    momentum: 0.9,
    training_epochs: 6,
  })
  expect(exported.default_min_bout_length).toBe(20)

  exported.emg_filter.bp_upper = 45
  await page.locator('#import-settings').setInputFiles({
    name: 'config.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(exported)),
  })
  await expect(page.locator('#filter-upper')).toHaveValue('45')
  // this isn't only for the group that's showing
  await selectSettings(page, 'General')
  await page.getByRole('button', { name: 'Use defaults' }).click()
  await expect(page.locator('#filter-upper')).toHaveValue('50')
  await expect(page.locator('#learning-rate')).toHaveValue('0.001')
  await expect(page.getByLabel('Use brain state 0')).not.toBeChecked()
})

test('choose a group of settings with the keyboard', async ({ page }) => {
  await page.goto('./')
  await page.getByRole('button', { name: 'Settings' }).click()
  const list = page.getByRole('listbox', { name: 'Groups of settings' })
  await expect(list).toBeFocused()
  const expectGroup = async (name: string) => {
    await expect(list.getByRole('option', { selected: true })).toHaveText(name)
    await expect(page.locator('#settings').getByRole('region')).toHaveCount(1)
    await expect(page.locator('#settings').getByRole('region', { name })).toBeVisible()
  }
  await expectGroup('General')
  await page.keyboard.press('ArrowUp')
  await expectGroup('General')
  await page.keyboard.press('ArrowDown')
  await expectGroup('Brain states')
  await page.keyboard.press('End')
  await expectGroup('Training')
  await page.keyboard.press('Home')
  await expectGroup('General')

  // the list is above the settings if there isn't much space
  const panel = page.locator('#settings-general')
  const isAbove = async () => {
    const [top, bottom] = [(await list.boundingBox())!, (await panel.boundingBox())!]
    return top.y + top.height <= bottom.y
  }
  expect(await isAbove()).toBe(false)
  await page.setViewportSize({ width: 500, height: 700 })
  expect(await isAbove()).toBe(true)
})

test('restore labels after closing the page without saving', async ({ page }) => {
  test.slow() // this loads the page several times
  await disableFilePicker(page)
  await openFixture(page)
  await page.keyboard.press('2')
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')

  // the browser should warn the user, and labels should be stored right away
  const warningPromise = page.waitForEvent('dialog')
  const reloadPromise = page.reload()
  const warning = await warningPromise
  expect(warning.type()).toBe('beforeunload')
  await warning.accept()
  await reloadPromise

  await openFixture(page)
  const dialog = page.locator('#recover')
  await expect(dialog).toBeVisible()
  await page.keyboard.press('Escape')
  await page.keyboard.press('3') // shortcuts don't work until the user decides
  await expect(dialog).toBeVisible()
  await page.getByRole('button', { name: 'Restore' }).click()
  await expect.poll(async () => (await getState(page)).labels).toEqual([2, -1, -1, -1, -1])
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')

  // the space bar shouldn't restore the labels again
  await page.keyboard.press('3')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(3)
  await page.keyboard.press('Space')
  await expect.poll(async () => (await getState(page)).epoch).toBe(1)
  expect((await getState(page)).labels).toEqual([3, -1, -1, -1, -1])

  // there's nothing to warn about after exporting, but the download might have been canceled
  const buffer = Buffer.from(await readDownload(await save(page)))
  await expect(page.locator('#save-status')).toHaveText(/Exported/)
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await expect(page.locator('#open')).toBeVisible()
  await openFixture(page)
  await expect(dialog).toBeVisible()

  // opening the exported file shows that it exists, so the copy isn't needed any more
  const exported = { name: 'exported.csv', mimeType: 'text/csv', buffer }
  await openRecording(page, fixture, exported, 200, 1)
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(dialog).toBeHidden()
  await openFixture(page)
  await expect(dialog).toBeHidden()
})

const testModel = fileURLToPath(new URL('../fixtures/model.pth', import.meta.url))
const automaticButton = (page: Page) => page.getByRole('button', { name: 'Score automatically' })
const scoreButton = (page: Page) => page.getByRole('button', { name: 'Score', exact: true })

const getConfidence = (page: Page) =>
  page.evaluate(() => {
    const { confidence } = window.accusleepy.screen.state
    return confidence && [...confidence]
  })

test('get the same scores as the desktop app', async ({ page }) => {
  await page.goto('./?performance')
  await page.getByRole('button', { name: 'Try a sample recording' }).click()
  await automaticButton(page).click()
  await expect(page.locator('#automatic').getByLabel('Minimum bout length')).toHaveValue('5')
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  await expect(page.locator('#warnings')).toBeHidden()

  // created by scripts/make_expected_scores.py
  const file = await readFile(new URL('../fixtures/sample_scores.csv', import.meta.url), 'utf8')
  const expected = file
    .trim()
    .split('\n')
    .slice(1)
    .map((line) => line.split(',').map(Number))
  expect((await getState(page)).labels).toEqual(expected.map(([label]) => label))
  const confidence = (await getConfidence(page))!
  expect(confidence).toHaveLength(expected.length)
  const differences = expected.map(([, score], i) => Math.abs(score - confidence[i]))
  expect(Math.max(...differences)).toBeLessThan(0.001)
})

// Safari runs the worker again if another file imports it, and the second copy doesn't know
// where Python is. Playwright's version of WebKit doesn't do this, so check the files instead.
test('never import the worker from another file', async () => {
  const assets = fileURLToPath(new URL('../../dist/assets/', import.meta.url))
  const scripts = (await readdir(assets)).filter((name) => name.endsWith('.js'))
  const workers = scripts.filter((name) => name.startsWith('worker-'))
  expect(workers).toHaveLength(1)
  for (const name of scripts) {
    // the page starts the worker, so it's supposed to have its name
    if (name.startsWith('index-')) continue
    expect(await readFile(assets + name, 'utf8'), name).not.toContain(workers[0])
  }
})

test('score automatically', async ({ page }) => {
  await disableFilePicker(page)
  const downloads: string[] = []
  page.on('request', (request) => {
    if (/ort-wasm.*\.wasm/.test(request.url())) downloads.push(request.url())
  })
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const { labels: original } = await getState(page)
  // this is large, so it should only be downloaded when it's needed
  expect(downloads).toEqual([])

  // if that fails, scoring should try again
  await page.route('**/ort-wasm*.wasm', (route) => route.abort())
  await automaticButton(page).click()
  const dialog = page.locator('#automatic')
  const error = dialog.getByRole('alert')
  await expect(error).toHaveText(/Check your internet connection/)
  await expect(page.locator('#label-counts')).toHaveText('REM: 20, Wake: 20, NREM: 20')
  await expect(
    page.locator('#automatic').getByLabel('Included model for 2.5-second epochs'),
  ).toBeChecked()
  await page.unroute('**/ort-wasm*.wasm')

  await page.locator('#automatic').getByLabel('Minimum bout length').fill('2')
  await scoreButton(page).click()
  await expect(error).toHaveText(/must be at least 2.5 seconds/)
  await page.locator('#automatic').getByLabel('Minimum bout length').fill('2.5')
  await scoreButton(page).click()
  await expect(dialog).toBeHidden()
  await expect(page.locator('#message')).toHaveText(/Scoring is complete/)
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')
  const { labels: scored } = await getState(page)
  expect(scored).not.toEqual(original)
  expect(scored.every((label) => [1, 2, 3].includes(label))).toBe(true)
  const confidence = (await getConfidence(page))!
  expect(confidence.every((score) => score > 1 / 3 - 1e-6 && score <= 1)).toBe(true)

  // the plots have to make space for the confidence scores, then remove it
  const getTop = async () => (await page.locator('#spectrogram-controls').boundingBox())!.y
  const top = await getTop()
  await page.keyboard.press('ControlOrMeta+z')
  await expect.poll(async () => (await getState(page)).labels).toEqual(original)
  expect(await getConfidence(page)).toBeNull()
  await expect.poll(getTop).toBeLessThan(top)
  await page.keyboard.press('ControlOrMeta+Shift+z')
  await expect.poll(async () => (await getState(page)).labels).toEqual(scored)
  await expect.poll(getTop).toBe(top)

  const lines = (await readDownload(await save(page))).trim().split('\n')
  expect(lines[0]).toBe('brain_state,confidence_score')
  expect(lines.slice(1).map((line) => Number(line.split(',')[0]))).toEqual(scored)
  expect(lines.slice(1).map((line) => Number(line.split(',')[1]))).toEqual(confidence)

  // go back to the original labels, so that the calibration is the same
  await page.keyboard.press('ControlOrMeta+z')
  await expect.poll(async () => (await getState(page)).labels).toEqual(original)
  await automaticButton(page).click()
  await page.locator('#automatic').getByLabel('Include confidence scores').uncheck()
  await scoreButton(page).click()
  await expect(dialog).toBeHidden()
  expect((await getState(page)).labels).toEqual(scored)
  expect(await getConfidence(page)).toBeNull()
  // the space bar shouldn't open the dialog again
  await page.keyboard.press('Space')
  await expect(dialog).toBeHidden()
})

test('only score undefined epochs, using a calibration file', async ({ page }) => {
  await disableFilePicker(page)
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save calibration file' }).click()
  const download = await downloadPromise
  expect(download.suggestedFilename()).toBe('mouse_calibration.csv')
  const contents = await readDownload(download)
  expect(contents).toMatch(/^mixture_mean,mixture_sd\n/)
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  const { labels: scored } = await getState(page)

  // without labels, a calibration file is needed
  page.on('dialog', (dialog) => dialog.accept())
  await openRecording(page)
  await expect(page.locator('#scoring')).toBeVisible()
  for (const _ of [0, 1]) {
    await page.keyboard.press('3')
    await page.keyboard.press('ArrowRight')
  }
  await automaticButton(page).click()
  const error = page.locator('#automatic').getByRole('alert')
  await scoreButton(page).click()
  await expect(error).toHaveText(/At least 3 labeled epochs per brain state .* Only 0 'REM'/)

  const calibrationFile = page.locator('#automatic').getByLabel('Choose a calibration file')
  const makeFile = (text: string) => ({
    name: 'calibration.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(text),
  })
  await calibrationFile.setInputFiles(makeFile('mixture_mean,mixture_sd\n1,2\n'))
  await expect(error).toHaveText(
    /^calibration.csv: The calibration file has 1 rows, but .* needs 184/,
  )
  await calibrationFile.setInputFiles(makeFile(contents.replace(/\n[^,]+,/, '\n,')))
  await expect(error).toHaveText(/are missing or invalid/)
  await calibrationFile.setInputFiles(makeFile(contents))
  await expect(error).toBeHidden()
  await expect(
    page.locator('#automatic').getByLabel('Calibration file', { exact: true }),
  ).toBeChecked()

  await page.locator('#automatic').getByLabel('Only overwrite undefined epochs').check()
  await page.locator('#automatic').getByLabel('Minimum bout length').fill('2.5')
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  const { labels } = await getState(page)
  expect(labels.slice(0, 2)).toEqual([3, 3])
  expect(labels).toHaveLength(scored.length)
  expect(labels).not.toContain(-1)
})

test('open a classification model', async ({ page }) => {
  // there isn't an included model for this epoch length
  await openRecording(page, fixture, undefined, 200, 1)
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  await expect(page.locator('#no-included-model')).toContainText('This recording uses 1 seconds')
  await expect(page.locator('#automatic').getByLabel('Included model')).toBeHidden()
  const dialog = page.locator('#automatic')
  const error = dialog.getByRole('alert')
  await scoreButton(page).click()
  await expect(error).toHaveText('Choose a model file')
  await page.locator('#automatic').getByLabel('Choose a model file').setInputFiles(testModel)
  await expect(error).toHaveText(/needs an epoch length of 2.5 seconds/)
  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()

  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  await page.locator('#automatic').getByLabel('Choose a model file').setInputFiles(makeLabels(1))
  await expect(page.locator('#automatic').getByLabel('Model file', { exact: true })).toBeChecked()
  await expect(error).toHaveText("This isn't a model file created by AccuSleePy")
  await page.locator('#automatic').getByLabel('Choose a model file').setInputFiles(testModel)
  await expect(error).toBeHidden()
  await scoreButton(page).click()
  await expect(dialog).toBeHidden()
  expect(await getConfidence(page)).toHaveLength(N_EPOCHS)
})

test('score recordings with different sampling rates', async ({ page }) => {
  await disableFilePicker(page)
  // the spectrogram's frequencies depend on this, which can add another feature
  await openRecording(page, recording, makeLabels(75), 200)
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save calibration file' }).click()
  const calibration = await (await downloadPromise).path()
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  expect(await getConfidence(page)).toHaveLength(75)
  await automaticButton(page).click()
  await page
    .locator('#automatic')
    .getByLabel('Choose a calibration file')
    .setInputFiles(calibration)
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()

  // EDF files can have an EEG with a very low sampling rate
  page.on('dialog', (dialog) => dialog.accept())
  await page.goto('./?performance')
  await page.locator('#recording').setInputFiles(makeEdfRecording())
  await page.locator('#labels').setInputFiles(makeLabels(N_EPOCHS))
  await page
    .locator('#open')
    .getByLabel('EEG channel')
    .selectOption({ label: 'Motion (50 Hz, uV)' })
  await page.getByRole('button', { name: 'View recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  await scoreButton(page).click()
  await expect(page.locator('#automatic-error')).toHaveText(/EEG sampling rate of at least 100 Hz/)
})

test('explain that an empty EEG cannot be scored', async ({ page }) => {
  const lines = recording.buffer.toString().split('\n')
  const contents = lines.map((line, i) => (i === 0 ? line : line.replace(/^[^,]+/, '0')))
  const file = { ...recording, buffer: Buffer.from(contents.join('\n')) }
  await openRecording(page, file, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  await automaticButton(page).click()
  await scoreButton(page).click()
  await expect(page.locator('#automatic-error')).toHaveText(/^The EEG is empty/)
})

test('cancel automatic scoring', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const { labels } = await getState(page)
  // wait until the dialog is closed before letting this finish
  let finishDownload = () => {}
  const canFinish = new Promise<void>((resolve) => {
    finishDownload = resolve
  })
  await page.route('**/ort-wasm*.wasm', async (route) => {
    await canFinish
    await route.continue()
  })
  await automaticButton(page).click()
  await scoreButton(page).click()
  await expect(page.locator('#automatic-progress')).toHaveText('Loading the model…')
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.locator('#automatic')).toBeHidden()
  finishDownload()

  await automaticButton(page).click()
  await expect(page.locator('#automatic-progress')).toBeHidden()
  await expect(page.locator('#model-status')).toBeHidden()
  expect((await getState(page)).labels).toEqual(labels)
  await expect(page.locator('#automatic').getByLabel('Minimum bout length')).toBeEnabled()
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  expect((await getState(page)).labels).not.toEqual(labels)
})

const makeFile = (name: string, contents: string | Uint8Array) => ({
  name,
  mimeType: 'text/csv',
  buffer: Buffer.from(contents),
})

const chooseRecording = (page: Page, name: string, contents: string | Uint8Array) =>
  page.getByLabel('Choose a recording file').setInputFiles(makeFile(name, contents))

/** Choose files for the recording that's selected, and then for new ones. */
async function addRecordings(
  page: Page,
  files: Record<string, string | Uint8Array>,
): Promise<void> {
  for (const [i, [name, contents]] of Object.entries(files).entries()) {
    if (i > 0) await page.getByRole('button', { name: 'Add', exact: true }).click()
    await chooseRecording(page, name, contents)
    await expect(page.locator('#details-recording')).toHaveText(name)
  }
}

/** Get every recording in the list. */
const getItems = (page: Page) => page.locator('#recording-list').getByRole('option')

const getItem = (page: Page, number: number) =>
  page.locator('#recording-list').getByRole('option', { name: `Recording ${number}`, exact: true })

const isSelected = (page: Page, number: number) =>
  expect(getItem(page, number)).toHaveAttribute('aria-selected', 'true')

/** Get the messages on the screen with a list of recordings. */
const getMessages = (page: Page) => page.locator('#message-log > div')

/** Select a recording in the list, and choose its label file. */
async function chooseLabels(page: Page, number: number, labels: string): Promise<void> {
  await getItem(page, number).click()
  await page.getByLabel('Choose a label file').setInputFiles(makeFile('labels.csv', labels))
}

/** Change the settings for training. */
async function setHyperparameters(page: Page, values: Record<string, number>): Promise<void> {
  await page.getByRole('button', { name: 'Change this in the settings' }).click()
  // this is next to a list of brain states
  await expect(page.getByLabel('Name of brain state 1')).toBeVisible()
  await selectSettings(page, 'Training')
  for (const [name, value] of Object.entries(values)) {
    await page.locator('#settings').getByLabel(name).fill(String(value))
  }
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(page.locator('#settings')).toBeHidden()
}

// each brain state has a different amplitude
const trainingRecording = makeRecording('eeg,emg', [20, 60, 180])
const trainingLabels = makeLabels(N_EPOCHS).buffer.toString()

test('train a model', async ({ page }) => {
  // this processes several recordings
  test.slow()
  await disableFilePicker(page)
  await page.goto('./')
  await page.locator('#sampling-rate').fill(String(SAMPLING_RATE))
  await page.getByRole('button', { name: 'Train a model' }).click()
  const trainButton = page.locator('#start-training')
  const blocked = page.locator('#training-blocked')
  const status = page.locator('#details-status')
  await expect(trainButton).toBeDisabled()
  // this isn't about a problem, since the user hasn't done anything yet
  await expect(blocked).toBeEmpty()
  const names = ['mouse1.csv', 'mouse2.csv', 'mouse3.csv', 'mouse4.csv']
  await addRecordings(page, Object.fromEntries(names.map((name) => [name, trainingRecording])))
  await expect(getItems(page)).toHaveText(names.map((_, i) => `Recording ${i + 1}`))

  // problems are shown right away
  await isSelected(page, 4)
  await expect(status).toHaveText('To train a model, choose a label file.')
  await expect(blocked).toContainText('Recordings 1, 2, 3, and 4 can’t be used yet')
  // the last label is missing, which can be corrected
  await chooseLabels(page, 1, trainingLabels.slice(0, -2))
  await expect(status).toHaveText('Ready for training.')
  await expect(blocked).toContainText('Recordings 2, 3, and 4 can’t be used yet')
  // there isn't any REM sleep
  await chooseLabels(page, 2, trainingLabels.replaceAll('1', '2'))
  await expect(status).toContainText('there are only 0 of REM')
  // we can't tell that this is wrong until the recording is processed
  await chooseLabels(page, 3, `${trainingLabels}1\n1\n`)
  await expect(status).toHaveText('Ready for training.')
  await chooseLabels(page, 4, trainingLabels)
  // every problem has to be fixed first
  await expect(blocked).toHaveText('Recording 2 can’t be used yet. Fix or remove it first.')
  await expect(trainButton).toBeDisabled()
  await getItem(page, 2).click()
  await page.getByRole('button', { name: 'Remove', exact: true }).click()
  await isSelected(page, 3)
  await expect(trainButton).toBeEnabled()
  await expect(blocked).toBeEmpty()

  // these can change too quickly to check them one at a time
  await page.evaluate(() => {
    const texts: string[] = []
    Object.assign(window, { progressTexts: texts })
    const label = document.querySelector('#workspace-progress span')!
    new MutationObserver(() => texts.push(label.textContent)).observe(label, { childList: true })
  })
  type ProgressWindow = Window & { progressTexts: string[] }
  const getProcessed = async () =>
    (await page.evaluate(() => (window as unknown as ProgressWindow).progressTexts)).filter(
      (text) => text.startsWith('Processing'),
    )
  const clearProgress = () =>
    page.evaluate(() => {
      ;(window as unknown as ProgressWindow).progressTexts.length = 0
    })

  // stop in the middle of a long process
  await setHyperparameters(page, { 'Batch size': 16, 'Training epochs': 1e6 })
  await trainButton.click()
  const progress = page.locator('#workspace-progress')
  await expect(page.locator('#add-recording')).toBeDisabled()
  await expect(progress).toContainText('Training…')
  await expect(progress).toContainText('hours left')
  expect(await getProcessed()).toEqual(
    [1, 3, 4].map((number, i) => `Processing Recording ${number} (${i + 1} of 3)`),
  )
  // the list can still be used to see what happened
  await getItem(page, 3).click()
  await expect(status).toContainText('The label file has 62 epochs, but the recording has 60')
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await page.getByRole('button', { name: 'Keep training' }).click()
  await expect(progress).toBeVisible()
  await page.getByRole('button', { name: 'Cancel', exact: true }).click()
  await expect(progress).toBeHidden()
  await expect(getMessages(page).last()).toContainText('Canceled')
  await expect(trainButton).toBeEnabled()

  // messages about problems have a button for finding the recording
  await isSelected(page, 3)
  await page
    .locator('#message-log .warning', { hasText: 'Recording 1:' })
    .getByRole('button', { name: 'Select' })
    .click()
  await isSelected(page, 1)
  await expect(page.locator('#recording-list')).toBeFocused()

  // recordings don't have to be processed again if nothing changed, unless there was a problem
  await setHyperparameters(page, { 'Batch size': 16, 'Training epochs': 20 })
  await clearProgress()
  await page.getByText('More options').click()
  await page.getByLabel('Calibrate confidence scores').selectOption('With 20% of epochs')
  await trainButton.click()
  const result = page.locator('#training-result')
  await expect(result).toBeVisible()
  expect(await getProcessed()).toEqual(['Processing Recording 3 (2 of 3)'])
  await expect(result).toContainText(
    'It was trained with 2 recordings. 1 recording couldn’t be used.',
  )
  // these are the same both times
  const problems = [
    /Training a model with 3 recordings…$/,
    /Warning: Recording 1: .*correct its length.*Select$/,
    /Error: Recording 3: The label file has 62 epochs.*Select$/,
  ]
  await expect(getMessages(page)).toHaveText([
    ...problems,
    /Canceled\.$/,
    ...problems,
    /Warning: Trained a model with 2 recordings\. 1 recording couldn’t be used\.$/,
  ])
  // there's nothing to select after removing it
  await getItem(page, 3).click()
  await page.getByRole('button', { name: 'Remove', exact: true }).click()
  await expect(page.locator('#message-log .error button:visible')).toHaveCount(0)
  await expect(page.locator('#message-log .warning button:visible')).toHaveCount(2)
  const agreement = page.locator('#training-agreement tbody tr')
  await expect(agreement).toHaveCount(4)
  const nCalibration = Math.round((2 * N_EPOCHS - 1) * 0.2)
  await expect(agreement.last()).toHaveText(new RegExp(`Total\\d+\\.\\d%${nCalibration}$`))

  // the model would be lost
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await page.getByRole('button', { name: 'Keep the model' }).click()
  await expect(result).toBeVisible()
  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save model' }).click()
  const download = await downloadPromise
  await expect(getMessages(page).last()).toContainText('Saved the model to your downloads folder')
  expect(download.suggestedFilename()).toMatch(/^model_2\.5s_\d{4}-\d\d-\d\d\.pth$/)
  const modelFile = await readFile(await download.path())
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await expect(page.locator('#start')).toBeVisible()

  // use the new model to score the same recording
  const file = { ...recording, buffer: Buffer.from(trainingRecording) }
  await openRecording(page, file, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const { labels } = await getState(page)
  await automaticButton(page).click()
  await page.locator('#automatic').getByLabel('Choose a model file').setInputFiles({
    name: 'model.pth',
    mimeType: 'application/octet-stream',
    buffer: modelFile,
  })
  await page.locator('#automatic').getByLabel('Minimum bout length').fill('2.5')
  await scoreButton(page).click()
  await expect(page.locator('#automatic')).toBeHidden()
  const { labels: scored } = await getState(page)
  const nCorrect = scored.filter((label, i) => label === labels[i]).length
  // training is random, so this won't always be perfect
  expect(nCorrect).toBeGreaterThan(N_EPOCHS * 0.8)
  expect(await getConfidence(page)).toHaveLength(N_EPOCHS)
})

test('choose something different for each recording', async ({ page }) => {
  const channels = ['EEG 1', 'EEG 2', 'neck'].map((label) => ({
    label,
    samplesPerRecord: SAMPLING_RATE,
    getValue: () => 0,
  }))
  const edf = makeEdf(channels, EPOCH_LENGTH * N_EPOCHS)
  await page.goto('./')
  await page.getByRole('button', { name: 'Train a model' }).click()
  // this is only in the native window
  await expect(page.getByRole('tab')).toHaveCount(0)
  await expect(page.locator('#open-recording')).toBeHidden()
  await addRecordings(page, { '1.edf': edf, '2.edf': edf, '3.csv': trainingRecording })
  const eeg = page.locator('#details').getByLabel('EEG channel')
  const emg = page.locator('#details').getByLabel('EMG channel')
  const rate = page.locator('#details').getByLabel('Sampling rate (Hz)')
  const status = page.locator('#details-status')
  const list = page.getByRole('listbox', { name: 'Recordings' })
  await list.press('Home')
  await expect(rate).toBeHidden()
  await expect(eeg).toHaveValue('0')
  await expect(status).toHaveText('Choose the EEG and EMG channels')
  await emg.selectOption({ index: 3 })
  await expect(status).toHaveText('To train a model, choose a label file.')

  // the arrow keys work too. The other recording didn't change.
  await list.press('ArrowDown')
  await isSelected(page, 2)
  await expect(emg).toHaveValue('')
  await expect(status).toHaveText('Choose the EEG and EMG channels')
  await eeg.selectOption({ index: 2 })
  await list.press('End')
  await expect(eeg).toBeHidden()

  // it uses the default sampling rate until it's changed
  const defaultRate = page.getByLabel('Default sampling rate')
  await expect(status).toHaveText('Enter the sampling rate')
  await defaultRate.fill('1000')
  await expect(rate).toHaveValue('1000')
  await rate.fill('500')
  await defaultRate.fill('800')
  await expect(rate).toHaveValue('500')
  await rate.fill('')
  await expect(status).toHaveText('Enter the sampling rate')
  await rate.blur()
  await expect(rate).toHaveValue('800')
  await defaultRate.fill('1000')
  await expect(rate).toHaveValue('1000')
  await rate.fill('500')

  // the list is still there after going back
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await page.getByRole('button', { name: 'Train a model' }).click()
  await list.press('Home')
  await expect(eeg).toHaveValue('0')
  await expect(emg).toHaveValue('2')

  // choosing another file keeps everything that could still be right
  await chooseLabels(page, 1, trainingLabels)
  await chooseRecording(page, '3.csv', trainingRecording)
  await expect(eeg).toBeHidden()
  await expect(rate).toHaveValue('1000')
  await expect(page.locator('#details-labels')).toHaveText('labels.csv')
  await chooseRecording(page, '1.edf', edf)
  await expect(eeg).toHaveValue('0')
  await expect(emg).toHaveValue('')
})

test('add and remove recordings', async ({ page }) => {
  await page.goto('./')
  await page.getByRole('button', { name: 'Train a model' }).click()
  const title = page.locator('#details').getByRole('heading')
  const file = page.locator('#details-recording')
  const add = page.getByRole('button', { name: 'Add', exact: true })
  const remove = page.getByRole('button', { name: 'Remove', exact: true })
  const expectNumbers = (...numbers: number[]) =>
    expect(getItems(page)).toHaveText(numbers.map((number) => `Recording ${number}`))
  await expectNumbers(1)
  await expect(title).toHaveText('Recording 1')
  await expect(file).toHaveText('None')
  await expect(page.locator('#details-status')).toBeHidden()

  await add.click()
  await add.click()
  await expectNumbers(1, 2, 3)
  await isSelected(page, 3)
  await expect(title).toHaveText('Recording 3')
  // new ones are numbered after the highest number, even if there's a gap
  await getItem(page, 2).click()
  await remove.click()
  await expectNumbers(1, 3)
  await isSelected(page, 3)
  await add.click()
  await expectNumbers(1, 3, 4)
  await remove.click()
  await isSelected(page, 3)
  await getItem(page, 1).click()
  await remove.click()
  await expectNumbers(3)

  // the last one is cleared instead
  await chooseRecording(page, 'mouse.csv', trainingRecording)
  await expect(file).toHaveText('mouse.csv')
  await chooseLabels(page, 3, trainingLabels)
  await page.locator('#details').getByLabel('Sampling rate (Hz)').fill('123')
  await remove.click()
  await expectNumbers(1)
  await isSelected(page, 1)
  await expect(title).toHaveText('Recording 1')
  await expect(file).toHaveText('None')
  await expect(page.locator('#details-labels')).toHaveText('None')
  await expect(page.locator('#details').getByLabel('Sampling rate (Hz)')).toHaveValue('')
  await expect(getMessages(page)).toHaveCount(0)
})

test('check files before training', async ({ page }) => {
  await page.goto('./')
  await page.getByRole('button', { name: 'Train a model' }).click()
  await chooseRecording(page, 'labels.csv', trainingLabels)
  await expect(getMessages(page)).toHaveText([
    /Error: Recording 1: labels\.csv isn’t a recording\./,
  ])
  await expect(page.locator('#details-recording')).toHaveText('None')
  await addRecordings(page, { 'mouse.csv': trainingRecording })
  const status = page.locator('#details-status')
  const trainButton = page.locator('#start-training')
  await page.getByLabel('Default sampling rate').fill(String(SAMPLING_RATE))
  await chooseLabels(page, 1, trainingRecording)
  await expect(status).toContainText('There is no "brain_state" column')
  await page.getByRole('button', { name: 'Clear the label file' }).click()
  await expect(page.locator('#details-labels')).toHaveText('None')

  const confident = trainingLabels
    .trim()
    .split('\n')
    .map((line, i) => `${line},${i === 0 ? 'confidence_score' : 0.5}`)
  await chooseLabels(page, 1, confident.join('\n'))
  await expect(page.locator('#training-warning')).toContainText('come from a model')
  await expect(trainButton).toBeEnabled()
  await chooseLabels(page, 1, trainingLabels)
  await expect(page.locator('#training-warning')).toBeHidden()

  // this isn't noticed until the recording is processed
  const rate = page.locator('#details').getByLabel('Sampling rate (Hz)')
  await rate.fill('90')
  await trainButton.click()
  await expect(getMessages(page).last()).toContainText('Error: None of the recordings')
  await expect(status).toContainText('EMG sampling rate must be higher than 100 Hz')
  await rate.fill(String(SAMPLING_RATE))
  await expect(status).toContainText('Ready for training')

  // what happened to one file has nothing to do with the next one
  await trainButton.click()
  await expect(page.locator('#training-result')).toBeVisible()
  await chooseRecording(page, 'short.csv', makeRecording('eeg,emg', [20]).slice(0, 200_000))
  await expect(page.locator('#details-recording')).toHaveText('short.csv')
  await trainButton.click()
  await page.getByRole('button', { name: 'Continue without saving' }).click()
  await expect(getMessages(page).last()).toContainText('Error: None of the recordings')
  await expect(status).toContainText('The label file has 60 epochs')
})

test('try the sample recording', async ({ page }) => {
  await page.goto('./?performance')
  await page.getByRole('button', { name: 'Try a sample recording' }).click()
  await expect(page.locator('#scoring')).toBeVisible()
  await expect(page.locator('#warnings')).toBeHidden()
  const { labels } = await getState(page)
  expect(labels).toHaveLength(1440)
  expect(labels).not.toContain(-1)
})

test('choose a theme', async ({ page }) => {
  await disableFilePicker(page)
  // light mode is the default, even if the system uses dark mode
  await page.emulateMedia({ colorScheme: 'dark' })
  await openFixture(page)
  await page.keyboard.press('2')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(2)

  const container = page.locator('#detail-container')
  const [light, dark] = ['rgb(255, 255, 255)', 'rgb(20, 23, 28)']
  const getPlots = () =>
    page.evaluate(() =>
      ['overview', 'detail'].map((id) =>
        (document.getElementById(id) as HTMLCanvasElement).toDataURL(),
      ),
    )
  /** Check that both sets of plots were redrawn. */
  const expectNewPlots = async (previous: string[]) => {
    await expect.poll(async () => (await getPlots())[0]).not.toBe(previous[0])
    await expect.poll(async () => (await getPlots())[1]).not.toBe(previous[1])
  }

  await expect(container).toHaveCSS('background-color', light)
  const lightPlots = await getPlots()
  await page.getByRole('button', { name: 'Options' }).click()
  const toggle = page.getByRole('switch', { name: 'Dark mode' })
  await expect(toggle).not.toBeChecked()
  await toggle.click()
  await expect(toggle).toBeChecked()
  await expect(container).toHaveCSS('background-color', dark)
  await expectNewPlots(lightPlots)
  expect((await getState(page)).labels).toEqual([2, -1, -1, -1, -1])
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')
  await page.keyboard.press('Escape')
  await page.keyboard.press('ControlOrMeta+z')
  await expect.poll(async () => (await getState(page)).labels[0]).toBe(-1)

  // remember it
  await page.reload()
  const form = page.locator('#open')
  await expect(form).toHaveCSS('background-color', 'rgb(26, 29, 35)')
  await expect(toggle).toBeChecked()
  await toggle.click()
  await expect(form).toHaveCSS('background-color', light)
  await page.reload()
  await expect(toggle).not.toBeChecked()
  await expect(form).toHaveCSS('background-color', light)
})

for (const theme of ['light', 'dark']) {
  test(`has no detectable accessibility problems in ${theme} mode`, async ({ page }) => {
    const check = async () => {
      const { violations } = await new AxeBuilder({ page }).analyze()
      expect(violations.map(({ id, nodes }) => [id, nodes.map(({ html }) => html)])).toEqual([])
    }
    await page.goto('./')
    if (theme === 'dark') await page.getByRole('switch', { name: 'Dark mode' }).click()
    await check()
    await page.getByRole('button', { name: 'Guide' }).click()
    await expect(page.locator('#guide')).toBeVisible()
    await check()
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: 'Settings' }).click()
    for (const name of ['General', 'Brain states', 'EMG filter', 'Automatic scoring', 'Training']) {
      await selectSettings(page, name)
      await check()
    }
    await page.getByRole('button', { name: 'Cancel' }).click()
    await page.getByRole('button', { name: 'Train a model' }).click()
    await check()
    await page.getByLabel('Default sampling rate').fill(String(SAMPLING_RATE))
    await addRecordings(page, { 'mouse.csv': trainingRecording, 'other.csv': trainingRecording })
    await expect(page.locator('#details-status')).toContainText('choose a label file')
    await check()
    await getItem(page, 2).click()
    await page.getByRole('button', { name: 'Remove', exact: true }).click()
    await chooseLabels(page, 1, trainingLabels)
    await page.getByText('More options').click()
    await setHyperparameters(page, { 'Training epochs': 1 })
    await page.locator('#start-training').click()
    await expect(page.locator('#training-result')).toBeVisible()
    await check()
    await page.getByRole('button', { name: 'Back', exact: true }).click()
    await check()
    await page.getByRole('button', { name: 'Continue without saving' }).click()
    await page.getByRole('button', { name: 'Try a sample recording' }).click()
    await expect(page.locator('#scoring')).toBeVisible()
    await check()
    await page.getByRole('button', { name: 'Options' }).click()
    await check()
    await page.keyboard.press('Escape')
    await automaticButton(page).click()
    await expect(page.locator('#model-status')).toBeHidden()
    await check()
    await page.locator('#automatic').getByLabel('Minimum bout length').fill('1')
    await scoreButton(page).click()
    await expect(page.locator('#automatic-error')).toBeVisible()
    await check()
    await page.keyboard.press('Escape')
    await page.keyboard.press('1')
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('2')
    await page.getByRole('button', { name: 'Back', exact: true }).click()
    await expect(page.locator('#confirm-close')).toBeVisible()
    await check()
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: 'Guide' }).click()
    await expect(page.locator('#scoring-guide')).toBeVisible()
    await check()
  })
}
