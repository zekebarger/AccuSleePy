import type { BrainState } from '../config'
import { ChunkedSignal, type DisplayScale } from '../signal'
import type { EpochRange, ScoringState } from '../state'
import type { PreparedRecording } from '../worker/protocol'
import {
  Canvas,
  CONTROLS_MARGIN,
  countDecimals,
  drawAxisLabel,
  drawFrame,
  formatTime,
  LEFT_MARGIN,
  type Rect,
  RIGHT_MARGIN,
} from './canvas'
import { palette } from './colors'
import { drawLabels, MIN_ROW_HEIGHT } from './labels'
import { drawTrace } from './trace'

/** Space above the EEG, in pixels */
const TOP_MARGIN = 2
const TIME_AXIS_HEIGHT = 22
/** Space below the labels, in pixels */
const BOTTOM_MARGIN = 2
/** Minimum space for each time on the axis, in pixels */
const MIN_TICK_SPACING = 80

/** Adjustments the user made to how a signal is displayed */
interface View {
  zoom: number
  /** distance to move the signal up, as a fraction of half the plot's height */
  offset: number
}

/** The lower plots: EEG, EMG, and labels for the epochs around the current one */
export class Detail {
  readonly #state: ScoringState
  readonly #canvas: Canvas
  readonly #signals: { name: string; signal: ChunkedSignal; display: DisplayScale; view: View }[]
  /** buttons displayed on top of each signal */
  readonly #controls: readonly HTMLElement[]
  readonly #samplesPerEpoch: number
  readonly #epochLength: number
  readonly #brainStates: readonly BrainState[]

  #showBoundaries = false
  /** what's on the canvas, or null if it needs to be redrawn for another reason */
  #drawn: { range: EpochRange; epoch: number; labelVersion: number } | null = null

  constructor(
    state: ScoringState,
    recording: PreparedRecording,
    brainStates: readonly BrainState[],
    canvas: HTMLCanvasElement,
    controls: readonly HTMLElement[],
  ) {
    this.#state = state
    this.#controls = controls
    this.#canvas = new Canvas(canvas)
    this.#signals = [
      { name: 'EEG', ...recording.eeg },
      { name: 'EMG', ...recording.emg },
    ].map(({ name, blocks, length, display }) => ({
      name,
      signal: new ChunkedSignal(blocks, length),
      display,
      view: { zoom: 1, offset: 0 },
    }))
    this.#samplesPerEpoch = recording.samplesPerEpoch
    this.#epochLength = recording.epochLength
    this.#brainStates = brainStates
  }

  /** whether to draw lines between epochs */
  get showBoundaries(): boolean {
    return this.#showBoundaries
  }

  set showBoundaries(value: boolean) {
    this.#showBoundaries = value
    this.#drawn = null
  }

  resize(): void {
    this.#canvas.resize()
    this.#drawn = null
    this.#controls.forEach((element, i) => {
      element.style.top = `${TOP_MARGIN + i * this.#heights.trace + CONTROLS_MARGIN}px`
    })
  }

  /** Height of the EEG and EMG, which are the same, and of the labels */
  get #heights() {
    const available = this.#canvas.height - TOP_MARGIN - TIME_AXIS_HEIGHT - BOTTOM_MARGIN
    // brain states need enough space for their names, up to a third of what's available
    const minLabelHeight = Math.min(this.#brainStates.length * MIN_ROW_HEIGHT, available / 3)
    const trace = Math.floor((available - Math.max(available * 0.205, minLabelHeight)) / 2)
    return { trace, labels: available - 2 * trace }
  }

  /** Find which signal is at a position on the canvas: 0 for EEG, 1 for EMG. */
  getSignalAt(x: number, y: number): number | null {
    if (x < LEFT_MARGIN || x > this.#canvas.width - RIGHT_MARGIN) return null
    const index = Math.floor((y - TOP_MARGIN) / this.#heights.trace)
    return index === 0 || index === 1 ? index : null
  }

  zoomSignal(index: number, factor: number): void {
    this.#signals[index].view.zoom *= factor
    this.#drawn = null
  }

  /** Move a signal up by some number of pixels. */
  panSignal(index: number, pixels: number): void {
    this.#signals[index].view.offset += pixels / (this.#heights.trace / 2)
    this.#drawn = null
  }

  resetSignal(index: number): void {
    this.#signals[index].view = { zoom: 1, offset: 0 }
    this.#drawn = null
  }

  draw(): void {
    const { detail, epoch, labels, labelVersion, epochsShown } = this.#state
    // objects describing ranges are replaced instead of being modified
    if (
      this.#drawn?.range === detail &&
      this.#drawn.epoch === epoch &&
      this.#drawn.labelVersion === labelVersion
    ) {
      return
    }
    this.#drawn = { range: detail, epoch, labelVersion }

    const context = this.#canvas.clear()
    const { width: canvasWidth } = this.#canvas
    const x = LEFT_MARGIN
    const width = Math.max(canvasWidth - LEFT_MARGIN - RIGHT_MARGIN, 1)
    const { trace: traceHeight, labels: labelHeight } = this.#heights
    const epochWidth = width / epochsShown
    const epochX = x + (epoch - detail.left) * epochWidth

    // everything else in these plots goes behind the signals
    const rects: Rect[] = this.#signals.map((_, i) => ({
      x,
      y: TOP_MARGIN + i * traceHeight,
      width,
      height: traceHeight,
    }))
    for (const rect of rects) drawFrame(context, rect)

    if (this.#showBoundaries) {
      context.fillStyle = palette.muted
      for (let i = 1; i < epochsShown; i++) {
        context.fillRect(x + i * epochWidth - 0.5, TOP_MARGIN, 1, traceHeight * 2)
      }
    }

    // current epoch
    context.fillStyle = palette.currentEpoch
    context.fillRect(epochX, TOP_MARGIN, epochWidth, traceHeight * 2)
    context.strokeStyle = palette.marker
    context.lineWidth = 1.5
    context.strokeRect(epochX, TOP_MARGIN, epochWidth, traceHeight * 2)

    rects.forEach((rect, i) => {
      this.#drawSignal(context, i, rect)
    })

    const axisY = TOP_MARGIN + traceHeight * 2
    const nDecimals = countDecimals(this.#epochLength)
    const epochsPerTick = Math.ceil(MIN_TICK_SPACING / epochWidth)
    for (let i = 0; i < epochsShown; i++) {
      const left = x + i * epochWidth
      const current = detail.left + i
      context.textAlign = 'center'
      if (current % epochsPerTick === 0) {
        // start time
        context.fillStyle = palette.muted
        context.fillText(formatTime(current * this.#epochLength, nDecimals), left, axisY + 12)
      }
    }
    drawLabels(
      context,
      { x, y: axisY + TIME_AXIS_HEIGHT, width, height: labelHeight },
      detail,
      labels,
      this.#brainStates,
      this.#canvas.pixelRatio,
    )
  }

  #drawSignal(context: CanvasRenderingContext2D, index: number, rect: Rect): void {
    const { name, signal, display, view } = this.#signals[index]
    const { detail } = this.#state
    const samples = signal.read(
      detail.left * this.#samplesPerEpoch,
      (detail.right + 1) * this.#samplesPerEpoch,
    )
    const yScale = (view.zoom * display.scale * rect.height) / 2
    const middle = rect.y + rect.height / 2
    const yOffset = middle + display.center * yScale - (view.offset * rect.height) / 2
    drawTrace(context, samples, rect, this.#canvas.pixelRatio, yScale, yOffset)
    drawAxisLabel(context, name, middle)
  }
}
