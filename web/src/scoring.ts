import { BRAIN_STATES, EPOCHS_SHOWN, UNDEFINED_LABEL } from './config'
import { UpdateTimer } from './performance'
import { countDecimals, formatTime } from './plots/canvas'
import { getStateColor } from './plots/colors'
import { Detail } from './plots/detail'
import { Overview } from './plots/overview'
import { LabelSaver } from './save'
import { ScoringState } from './state'
import type { PreparedRecording } from './worker/protocol'

/** Zoom out by this factor for each step of the scroll wheel */
const ZOOM_FACTOR = 1.1
/** Approximate size of one step of a scroll wheel, in pixels */
const WHEEL_STEP = 100
/** Pixels per unit of WheelEvent.deltaY, for each WheelEvent.deltaMode */
const WHEEL_UNITS = [1, 33, 400]

function getElement<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T
}

/** Get the digit that was pressed, including on keyboards where that needs shift. */
export function getDigit(event: Pick<KeyboardEvent, 'key' | 'code' | 'shiftKey'>): number | null {
  if (event.shiftKey) return null
  if (/^\d$/.test(event.key)) return Number(event.key)
  const match = /^Digit(\d)$/.exec(event.code)
  return match ? Number(match[1]) : null
}

/** The screen for viewing and labeling a recording */
export class ScoringScreen {
  readonly state: ScoringState
  readonly timer = new UpdateTimer()
  readonly #overview: Overview
  readonly #detail: Detail
  readonly #saver: LabelSaver
  readonly #epochLength: number
  readonly #digits = new Set(BRAIN_STATES.map(({ digit }) => digit))
  readonly #position = getElement('position')
  readonly #status = getElement('save-status')
  #savedVersion = 0
  #saving = false
  /** when the first event that hasn't been displayed yet occurred */
  #pendingSince: number | null = null

  constructor(recording: PreparedRecording, labelFilename: string) {
    this.state = new ScoringState(recording.labels, EPOCHS_SHOWN)
    this.#epochLength = recording.epochLength
    this.#saver = new LabelSaver(labelFilename)
    const overviewCanvas = getElement<HTMLCanvasElement>('overview')
    const overlayCanvas = getElement<HTMLCanvasElement>('overlay')
    const detailCanvas = getElement<HTMLCanvasElement>('detail')
    this.#overview = new Overview(this.state, recording, overviewCanvas, overlayCanvas)
    this.#detail = new Detail(this.state, recording, detailCanvas)

    this.#createLegend()
    window.addEventListener('keydown', (event) => this.#onKeyDown(event))
    getElement('save').addEventListener('click', () => void this.#save())

    overlayCanvas.addEventListener('pointerdown', (event) => {
      const epoch = event.button === 0 ? this.#overview.getEpochAt(event.offsetX) : null
      if (epoch === null) return
      this.state.jump(epoch)
      this.#requestUpdate(event)
    })
    overlayCanvas.addEventListener('pointermove', (event) => {
      this.#overview.setHover(event.offsetX)
      this.#requestUpdate(event)
    })
    overlayCanvas.addEventListener('pointerleave', (event) => {
      this.#overview.setHover(null)
      this.#requestUpdate(event)
    })
    overlayCanvas.addEventListener(
      'wheel',
      (event) => {
        event.preventDefault()
        const steps = (event.deltaY * WHEEL_UNITS[event.deltaMode]) / WHEEL_STEP
        this.state.zoom(ZOOM_FACTOR ** steps)
        this.#requestUpdate(event)
      },
      { passive: false },
    )

    // this also draws everything for the first time
    const observer = new ResizeObserver(() => this.#resize())
    observer.observe(overviewCanvas)
    observer.observe(detailCanvas)
    // the resolution can change without affecting the layout
    window.addEventListener('resize', () => this.#resize())
  }

  #createLegend(): void {
    const items = [
      ...BRAIN_STATES.map(({ name, digit }) => [String(digit), name, getStateColor(digit)]),
      ['⌫', 'Undefined', ''],
    ]
    getElement('legend').replaceChildren(
      ...items.map(([key, name, color]) => {
        const item = document.createElement('span')
        const keyElement = document.createElement('kbd')
        keyElement.textContent = key
        if (color) keyElement.style.borderBottomColor = color
        item.append(keyElement, ` ${name}`)
        return item
      }),
    )
  }

  #onKeyDown(event: KeyboardEvent): void {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault()
      if (!event.repeat) void this.#save()
      return
    }
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return

    const digit = getDigit(event)
    if (event.key === 'ArrowRight') this.state.step(1)
    else if (event.key === 'ArrowLeft') this.state.step(-1)
    else if (event.key === 'Backspace') this.state.setLabel(UNDEFINED_LABEL)
    else if (digit !== null && this.#digits.has(digit)) this.state.setLabel(digit)
    else return
    event.preventDefault()
    this.#requestUpdate(event)
  }

  /** Update the screen before the next frame is displayed. */
  #requestUpdate(event: Event): void {
    if (this.#pendingSince !== null) return
    this.#pendingSince = event.timeStamp
    requestAnimationFrame(() => {
      const start = performance.now()
      this.#draw()
      this.timer.record(this.#pendingSince ?? start, start, performance.now())
      this.#pendingSince = null
    })
  }

  #resize(): void {
    this.#overview.resize()
    this.#detail.resize()
    this.#draw()
  }

  #draw(): void {
    this.#overview.draw()
    this.#detail.draw()
    const { epoch, nEpochs } = this.state
    const time = formatTime(epoch * this.#epochLength, countDecimals(this.#epochLength))
    this.#position.textContent =
      `Epoch ${(epoch + 1).toLocaleString('en')} of ${nEpochs.toLocaleString('en')} · ${time}`
    if (this.state.labelVersion !== this.#savedVersion && !this.#saving) {
      this.#setStatus('Unsaved changes')
    }
  }

  #setStatus(text: string): void {
    if (this.#status.textContent !== text) this.#status.textContent = text
  }

  async #save(): Promise<void> {
    if (this.#saving) return
    this.#saving = true
    const version = this.state.labelVersion
    try {
      const message = await this.#saver.save(this.state.labels)
      if (message !== null) {
        this.#savedVersion = version
        this.#setStatus(message)
      }
    } catch (error) {
      console.error(error)
      this.#setStatus(`Couldn't save: ${error instanceof Error ? error.message : error}`)
      return
    } finally {
      this.#saving = false
    }
    // labels might have changed while the file was being saved
    if (this.state.labelVersion !== this.#savedVersion) this.#setStatus('Unsaved changes')
  }
}
