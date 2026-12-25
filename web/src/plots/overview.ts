import { type BrainState, UNDEFINED_LABEL } from '../config'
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
import { getConfidenceColor, getStateColor, palette } from './colors'
import { drawLabels, MIN_ROW_HEIGHT } from './labels'
import { SpectrogramImage } from './spectrogram'
import { drawTrace } from './trace'

const MARKER_HEIGHT = 16
const CONFIDENCE_HEIGHT = 28
/** Space needed to the right of the mouse for a confidence score, in pixels */
const SCORE_WIDTH = 80
/** Minimum space between frequencies on the spectrogram's axis, in pixels */
const MIN_FREQUENCY_SPACING = 14
const TIME_AXIS_HEIGHT = 22
/** Possible intervals between frequencies on the spectrogram's axis, in Hz */
const FREQUENCY_INTERVALS = [10, 20]
/** Distance between the first or last frequency's label and the edge of the spectrogram */
const FREQUENCY_LABEL_OFFSET = 6
/** Possible intervals between ticks on the time axis, in seconds */
const TICK_INTERVALS = [
  1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400,
]
const MIN_TICK_SPACING = 90

/** Epochs that are being selected, and the label they'll be given */
export interface Selection {
  range: EpochRange
  label: number
}

/** The upper plots: confidence scores, brain states, spectrogram, and EMG power */
export class Overview {
  readonly #state: ScoringState
  readonly #canvas: Canvas
  /** Drawn on top, so that the marker can move without redrawing the plots */
  readonly #overlay: Canvas
  /** buttons displayed on top of the spectrogram */
  readonly #controls: HTMLElement
  /** buttons displayed to the left of the spectrogram */
  readonly #zoomControls: HTMLElement
  readonly #spectrogram: SpectrogramImage
  /** displays the confidence score that the mouse is over */
  readonly #score: HTMLElement
  readonly #brainStates: readonly BrainState[]
  readonly #emgPower: Float32Array
  readonly #emgRange: [number, number]
  readonly #epochLength: number
  /** the lowest confidence score in each column of its plot, or NaN if any are missing */
  #lowestConfidence = new Float64Array()
  #drawn: { range: EpochRange; labelVersion: number } | null = null
  /** whether the buttons are positioned to leave space for confidence scores */
  #hasConfidence = false
  /** position of the mouse, if it's over an epoch */
  #hover: { x: number; y: number } | null = null
  #selection: Selection | null = null

  constructor(
    state: ScoringState,
    recording: PreparedRecording,
    brainStates: readonly BrainState[],
    canvas: HTMLCanvasElement,
    overlay: HTMLCanvasElement,
    controls: HTMLElement,
    zoomControls: HTMLElement,
    score: HTMLElement,
  ) {
    this.#state = state
    this.#canvas = new Canvas(canvas)
    this.#overlay = new Canvas(overlay)
    this.#controls = controls
    this.#zoomControls = zoomControls
    this.#score = score
    this.#spectrogram = new SpectrogramImage(recording.spectrogram, recording.frequencyRanges)
    this.#brainStates = brainStates
    this.#emgPower = recording.emgPower
    this.#emgRange = this.#emgPower.reduce<[number, number]>(
      ([min, max], value) => [Math.min(min, value), Math.max(max, value)],
      [Infinity, -Infinity],
    )
    this.#epochLength = recording.epochLength
  }

  get #layout() {
    const x = LEFT_MARGIN
    const width = Math.max(this.#canvas.width - LEFT_MARGIN - RIGHT_MARGIN, 1)
    const confidenceHeight = this.#state.confidence ? CONFIDENCE_HEIGHT : 0
    // leave a small gap below the confidence scores
    const top = confidenceHeight > 0 ? confidenceHeight + 6 : 2
    const available = this.#canvas.height - MARKER_HEIGHT - TIME_AXIS_HEIGHT - top - 2
    // brain states need enough space for their names, up to half of what's available
    const minLabelHeight = Math.min(this.#brainStates.length * MIN_ROW_HEIGHT, available / 2)
    const labelHeight = Math.round(Math.max(available * 0.248, minLabelHeight))
    const spectrogramHeight = Math.round((available - labelHeight) * 0.596)
    const confidence: Rect = { x, y: 2, width, height: confidenceHeight }
    const labels: Rect = { x, y: top, width, height: labelHeight }
    const spectrogram: Rect = {
      x,
      y: labels.y + labelHeight + MARKER_HEIGHT,
      width,
      height: spectrogramHeight,
    }
    const emg: Rect = {
      x,
      y: spectrogram.y + spectrogramHeight + TIME_AXIS_HEIGHT,
      width,
      height: available - labelHeight - spectrogramHeight,
    }
    return { confidence, labels, spectrogram, emg }
  }

  resize(): void {
    this.#canvas.resize()
    this.#overlay.resize()
    this.#positionControls()
    this.#drawn = null
  }

  #positionControls(): void {
    const { spectrogram } = this.#layout
    this.#controls.style.top = `${spectrogram.y + CONTROLS_MARGIN}px`
    this.#zoomControls.style.top = `${spectrogram.y + spectrogram.height / 2}px`
    this.#hasConfidence = this.#state.confidence !== null
  }

  /** Check whether a position on the canvas is on the spectrogram. */
  isOnSpectrogram(x: number, y: number): boolean {
    const { spectrogram: rect } = this.#layout
    return x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height
  }

  /** Find the epoch at a position on the canvas, or null if it's not on a plot. */
  getEpochAt(x: number): number | null {
    const { left, right } = this.#state.overview
    const { labels } = this.#layout
    const position = left + ((x - labels.x) / labels.width) * (right - left + 1)
    return position >= left && position < right + 1 ? Math.floor(position) : null
  }

  /** Find the visible epoch that's closest to a position on the canvas. */
  getClosestEpoch(x: number): number {
    const { left, right } = this.#state.overview
    const { labels } = this.#layout
    const epoch = left + Math.floor(((x - labels.x) / labels.width) * (right - left + 1))
    return Math.min(Math.max(epoch, left), right)
  }

  /** Show which epoch would be selected by a click, and its confidence score if that's here. */
  setHover(position: { x: number; y: number } | null): void {
    this.#hover = position && this.getEpochAt(position.x) !== null ? position : null
  }

  /** Preview a change to the labels. */
  setSelection(selection: Selection | null): void {
    this.#selection = selection
  }

  /** Make the spectrogram brighter (factor < 1) or dimmer (factor > 1). */
  adjustBrightness(factor: number): void {
    this.#spectrogram.colorRangeFactor *= factor
    this.#drawn = null
  }

  resetBrightness(): void {
    this.#spectrogram.colorRangeFactor = 1
    this.#drawn = null
  }

  /** Show every frequency in the spectrogram, or only the default range. */
  set showAllFrequencies(value: boolean) {
    this.#spectrogram.showAllFrequencies = value
    this.#drawn = null
  }

  /** Use a logarithmic scale for the spectrogram's colors, or a linear one. */
  set useLogScale(value: boolean) {
    this.#spectrogram.useLogScale = value
    this.#drawn = null
  }

  draw(): void {
    const { overview: range, labelVersion, confidence } = this.#state
    if (this.#hasConfidence !== (confidence !== null)) this.#positionControls()
    // objects describing ranges are replaced instead of being modified
    if (this.#drawn?.range !== range || this.#drawn.labelVersion !== labelVersion) {
      this.#drawPlots(range)
      this.#drawn = { range, labelVersion }
    }
    this.#drawOverlay(range)
  }

  #drawPlots(range: EpochRange): void {
    const context = this.#canvas.clear()
    const { labels, spectrogram, emg } = this.#layout
    this.#drawConfidence(context, range)
    drawLabels(
      context,
      labels,
      range,
      this.#state.labels,
      this.#brainStates,
      this.#canvas.pixelRatio,
    )

    const pixelWidth = spectrogram.width * this.#canvas.pixelRatio
    this.#spectrogram.draw(context, spectrogram, range, pixelWidth)
    drawFrame(context, spectrogram)
    this.#drawFrequencyAxis(context, spectrogram)
    this.#drawTimeAxis(context, spectrogram, range)
    this.#drawEmgPower(context, emg, range)
  }

  #drawFrequencyAxis(context: CanvasRenderingContext2D, rect: Rect): void {
    const { maxFrequency } = this.#spectrogram.range
    // keep the first and last labels within the plot
    const top = rect.y + FREQUENCY_LABEL_OFFSET
    const bottom = rect.y + rect.height - FREQUENCY_LABEL_OFFSET + 1
    drawAxisLabel(context, `${Number(maxFrequency.toFixed(1))} Hz`, top, palette.muted)
    drawAxisLabel(context, '0', bottom, palette.muted)

    const pixelsPerHz = rect.height / maxFrequency
    const interval = FREQUENCY_INTERVALS.find((i) => i * pixelsPerHz >= MIN_FREQUENCY_SPACING)
    if (interval === undefined) return
    for (let frequency = interval; frequency < maxFrequency; frequency += interval) {
      const y = rect.y + rect.height - frequency * pixelsPerHz
      // for example, there might not be enough space for both 60 and 64 Hz
      if (y - top < MIN_FREQUENCY_SPACING) break
      drawAxisLabel(context, String(frequency), y, palette.muted)
    }
  }

  #drawConfidence(context: CanvasRenderingContext2D, { left, right }: EpochRange): void {
    const { confidence } = this.#state
    if (!confidence) return
    const { confidence: rect } = this.#layout
    const nEpochs = right - left + 1
    // Show the lowest score in each column, since those epochs need attention
    const nColumns = Math.min(nEpochs, Math.ceil(rect.width * this.#canvas.pixelRatio))
    const lowest = new Float64Array(nColumns).fill(1)
    for (let epoch = left; epoch <= right; epoch++) {
      const column = Math.floor(((epoch - left) * nColumns) / nEpochs)
      // if any scores are missing, the result is NaN
      lowest[column] = Math.min(lowest[column], confidence[epoch])
    }
    this.#lowestConfidence = lowest
    // draw missing scores as 0
    const getScore = (column: number) => lowest[column] || 0
    const width = rect.width / nColumns
    const toY = (score: number) => rect.y + (1 - score) * (rect.height - 1)
    for (let column = 0; column < nColumns; column++) {
      const score = getScore(column)
      const x = rect.x + column * width
      context.fillStyle = getConfidenceColor(score)
      context.fillRect(x, rect.y, width, rect.height)
      // a line that reaches the previous column
      const y = toY(score)
      const previousY = column > 0 ? toY(getScore(column - 1)) : y
      context.fillStyle = palette.text
      context.fillRect(x, y, width, 1)
      context.fillRect(x, Math.min(y, previousY), Math.min(width, 1), Math.abs(y - previousY) + 1)
    }
    drawFrame(context, rect)
    drawAxisLabel(context, 'Confid.', rect.y + rect.height / 2)
  }

  #drawTimeAxis(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const startTime = left * this.#epochLength
    const duration = (right - left + 1) * this.#epochLength
    const minInterval = (duration * MIN_TICK_SPACING) / rect.width
    const interval =
      TICK_INTERVALS.find((i) => i >= minInterval) ?? TICK_INTERVALS[TICK_INTERVALS.length - 1]
    const y = rect.y + rect.height
    context.fillStyle = palette.muted
    context.strokeStyle = palette.muted
    context.textAlign = 'center'
    context.beginPath()
    for (
      let time = Math.ceil(startTime / interval) * interval;
      time <= startTime + duration;
      time += interval
    ) {
      const x = rect.x + ((time - startTime) / duration) * rect.width
      context.moveTo(x, y)
      context.lineTo(x, y + 4)
      // don't let the text go past the edge of the canvas
      const textX = Math.min(x, this.#canvas.width - 28)
      context.fillText(formatTime(time, countDecimals(interval)), textX, y + 12)
    }
    context.stroke()
  }

  #drawEmgPower(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const [min, max] = this.#emgRange
    const yScale = max > min ? (rect.height * 0.92) / (max - min) : 0
    const bottom = rect.y + rect.height * 0.96
    drawTrace(
      context,
      this.#emgPower.subarray(left, right + 1),
      rect,
      this.#canvas.pixelRatio,
      yScale,
      bottom + min * yScale,
    )
    drawFrame(context, rect)
    drawAxisLabel(context, 'EMG', rect.y + rect.height / 2 - 7)
    drawAxisLabel(context, 'power', rect.y + rect.height / 2 + 7)
  }

  /** If the mouse is over the confidence plot, show the score that's drawn there. */
  #updateScore(): void {
    const { confidence: rect } = this.#layout
    const lowest = this.#lowestConfidence
    const position = this.#hover
    const isVisible =
      this.#state.confidence !== null &&
      position !== null &&
      position.y >= rect.y &&
      position.y <= rect.y + rect.height
    this.#score.hidden = !isVisible
    if (!isVisible) return
    const column = Math.floor(((position.x - rect.x) / rect.width) * lowest.length)
    const score = lowest[column]
    this.#score.textContent = Number.isNaN(score) ? 'No score' : score.toFixed(2)
    this.#score.style.left = `${position.x}px`
    this.#score.style.top = `${rect.y + rect.height / 2}px`
    // stay inside of the plot
    this.#score.classList.toggle('left', position.x + SCORE_WIDTH > rect.x + rect.width)
  }

  #drawOverlay({ left, right }: EpochRange): void {
    const context = this.#overlay.clear()
    const { labels, spectrogram, emg } = this.#layout
    const pixelsPerEpoch = labels.width / (right - left + 1)
    const toX = (epoch: number) => labels.x + (epoch - left) * pixelsPerEpoch

    this.#updateScore()
    if (this.#hover) {
      context.fillStyle = palette.hover
      for (const { y, height } of [labels, spectrogram, emg]) {
        context.fillRect(this.#hover.x - 0.5, y, 1, height)
      }
    }

    if (this.#selection) {
      const { range, label } = this.#selection
      // the keyboard can move the plots during a drag, so part of this might be hidden
      const start = toX(Math.max(range.left, left))
      const width = Math.max(toX(Math.min(range.right, right) + 1) - start, 0)
      const color = label === UNDEFINED_LABEL ? palette.undefined : getStateColor(label)
      context.fillStyle = color
      context.globalAlpha = 0.45
      context.fillRect(start, labels.y, width, labels.height)
      context.globalAlpha = 0.12
      context.fillRect(start, spectrogram.y, width, emg.y + emg.height - spectrogram.y)
      context.globalAlpha = 1
      context.strokeStyle = color
      context.lineWidth = 2
      context.strokeRect(start, labels.y, width, labels.height)
    }

    // range shown in the lower plots, and the current epoch
    const { detail, epoch } = this.#state
    const y = labels.y + labels.height + MARKER_HEIGHT / 2
    context.fillStyle = palette.marker
    context.fillRect(toX(detail.left), y - 1, toX(detail.right + 1) - toX(detail.left), 2)
    const x = toX(epoch + 0.5)
    context.beginPath()
    context.moveTo(x, y - 6)
    context.lineTo(x + 6, y)
    context.lineTo(x, y + 6)
    context.lineTo(x - 6, y)
    context.fill()
  }
}
