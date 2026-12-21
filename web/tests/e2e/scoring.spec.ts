import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { expect, type Page, test } from '@playwright/test'
import type { ScoringScreen } from '../../src/scoring'

declare const window: Window & { accusleepy: { screen: ScoringScreen } }

const SAMPLING_RATE = 250
const EPOCH_LENGTH = 2.5
const N_EPOCHS = 60

/** Create a recording with an amplitude that changes every 10 epochs. */
function makeRecording(columns = 'eeg,emg'): string {
  const lines = [columns]
  for (let i = 0; i < SAMPLING_RATE * EPOCH_LENGTH * N_EPOCHS; i++) {
    const time = i / SAMPLING_RATE
    const amplitude = Math.floor(time / EPOCH_LENGTH / 10) % 2 ? 100 : 20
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
  await page.goto('/?performance')
  await page.locator('#recording').setInputFiles(file)
  if (labels) await page.locator('#labels').setInputFiles(labels)
  await page.locator('#sampling-rate').fill(String(samplingRate))
  await page.locator('#epoch-length').fill(String(epochLength))
  await page.getByRole('button', { name: 'Open' }).click()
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

test('label a recording and download the labels', async ({ page }) => {
  const origins = new Set<string>()
  page.on('request', (request) => {
    if (!/^(blob|data):/.test(request.url())) origins.add(new URL(request.url()).origin)
  })
  // use the same method of saving in every browser
  await page.addInitScript(() => delete window.showSaveFilePicker)

  await openRecording(page)
  await expect(page.locator('#position')).toHaveText('Epoch 1 of 60 · 00:00:00.0')
  await page.keyboard.press('2')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('3')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('1')
  await page.keyboard.press('Backspace')
  await page.keyboard.press('9') // not a brain state
  await expect(page.locator('#position')).toHaveText('Epoch 3 of 60 · 00:00:05.0')
  await expect(page.locator('#save-status')).toHaveText('Unsaved changes')

  const downloadPromise = page.waitForEvent('download')
  await page.keyboard.press('ControlOrMeta+s')
  const download = await downloadPromise
  expect(download.suggestedFilename()).toBe('mouse_labels.csv')
  const expected = `brain_state\n2\n3\n${'-1\n'.repeat(N_EPOCHS - 2)}`
  expect(await readFile(await download.path(), 'utf8')).toBe(expected)
  await expect(page.locator('#save-status')).toHaveText('Downloaded mouse_labels.csv')

  // everything should be loaded from the server that hosts the app
  expect([...origins]).toEqual([new URL(page.url()).origin])
})

test('navigate with the mouse', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS))
  await expect(page.locator('#scoring')).toBeVisible()
  const overlay = page.locator('#overlay')
  const box = (await overlay.boundingBox())!

  // the middle of the plots, taking their margins into account
  await overlay.click({ position: { x: 72 + (box.width - 88) / 2 + 2, y: 30 } })
  expect((await getState(page)).epoch).toBe(30)

  await page.mouse.wheel(0, -500)
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 12, right: 48 })
  await page.mouse.wheel(0, 5000)
  await expect.poll(async () => (await getState(page)).overview).toEqual({ left: 0, right: 59 })
})

test('open a parquet file', async ({ page }) => {
  const file = fileURLToPath(new URL('../fixtures/snappy.parquet', import.meta.url))
  await openRecording(page, file, undefined, 200, 1)
  await expect(page.locator('#position')).toHaveText('Epoch 1 of 5 · 00:00:00')
})

test('resample when epochs have a fractional number of samples', async ({ page }) => {
  // 250.3 Hz * 2.5 sec = 625.75 samples
  await openRecording(page, recording, undefined, 250.3)
  await expect(page.locator('#position')).toHaveText(/Epoch 1 of 60/)
})

test('correct labels that are off by one epoch', async ({ page }) => {
  await openRecording(page, recording, makeLabels(N_EPOCHS - 1))
  await expect(page.locator('#warnings')).toHaveText(/An undefined epoch was added/)
  expect((await getState(page)).labels.slice(-2)).toEqual([3, -1])
})

test('explain errors, then try again', async ({ page }) => {
  await openRecording(page, recording, makeLabels(50))
  const error = page.getByRole('alert')
  await expect(error).toHaveText(/label file has 50 epochs, but the recording has 60/)

  await page.locator('#labels').setInputFiles([])
  await page.locator('#sampling-rate').fill('90')
  await page.getByRole('button', { name: 'Open' }).click()
  await expect(error).toHaveText(/must be higher than 100 Hz/)

  await page.locator('#recording').setInputFiles({
    name: 'bad.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(makeRecording('a,b')),
  })
  await page.getByRole('button', { name: 'Open' }).click()
  await expect(error).toHaveText(/no "eeg" column in this file. It contains: "a", "b"/)

  await page.locator('#recording').setInputFiles(recording)
  await page.locator('#sampling-rate').fill(String(SAMPLING_RATE))
  await page.getByRole('button', { name: 'Open' }).click()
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
