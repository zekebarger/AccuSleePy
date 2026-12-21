import { BRAIN_STATES } from '../config'
import { ChunkedSignal, type DisplayScale } from '../signal'
import type { ScoringState } from '../state'
import type { PreparedRecording } from '../worker/protocol'
import {
  Canvas,
  countDecimals,
  drawAxisLabel,
  drawFrame,
  formatTime,
  LEFT_MARGIN,
  MARKER_COLOR,
  MUTED_COLOR,
  type Rect,
  RIGHT_MARGIN,
} from './canvas'
import { getStateColor, UNDEFINED_COLOR } from './colors'
import { drawTrace } from './trace'

const TIME_AXIS_HEIGHT = 22
const LABEL_HEIGHT = 30

/** Choose black or white text, whichever is easier to read on this color. */
function getTextColor(background: string): string {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const value = Number.parseInt(background.slice(i, i + 2), 16) / 255
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  })
  const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
  return luminance > 0.179 ? '#000000' : '#ffffff'
}

/** The lower plots: EEG, EMG, and labels for the epochs around the current one */
export class Detail {
  readonly #state: ScoringState
  readonly #canvas: Canvas
  readonly #signals: { name: string; signal: ChunkedSignal; display: DisplayScale }[]
  readonly #samplesPerEpoch: number
  readonly #epochLength: number
  readonly #styles: Map<number, { name: string; color: string; textColor: string }>

  constructor(state: ScoringState, recording: PreparedRecording, canvas: HTMLCanvasElement) {
    this.#state = state
    this.#canvas = new Canvas(canvas)
    this.#signals = [
      { name: 'EEG', ...recording.eeg },
      { name: 'EMG', ...recording.emg },
    ].map(({ name, blocks, length, display }) => ({
      name,
      signal: new ChunkedSignal(blocks, length),
      display,
    }))
    this.#samplesPerEpoch = recording.samplesPerEpoch
    this.#epochLength = recording.epochLength
    this.#styles = new Map(
      BRAIN_STATES.map(({ name, digit }) => {
        const color = getStateColor(digit)
        return [digit, { name, color, textColor: getTextColor(color) }]
      }),
    )
  }

  resize(): void {
    this.#canvas.resize()
  }

  draw(): void {
    const context = this.#canvas.clear()
    const { width: canvasWidth, height: canvasHeight } = this.#canvas
    const { detail, epoch, labels, epochsShown } = this.#state
    const x = LEFT_MARGIN
    const width = Math.max(canvasWidth - LEFT_MARGIN - RIGHT_MARGIN, 1)
    const traceHeight = Math.floor((canvasHeight - TIME_AXIS_HEIGHT - LABEL_HEIGHT - 4) / 2)
    const epochWidth = width / epochsShown
    const epochX = x + (epoch - detail.left) * epochWidth

    // current epoch
    context.fillStyle = 'rgb(214 32 78 / 7%)'
    context.fillRect(epochX, 2, epochWidth, traceHeight * 2)

    this.#signals.forEach((_, i) => {
      this.#drawSignal(context, i, { x, y: 2 + i * traceHeight, width, height: traceHeight })
    })

    context.strokeStyle = MARKER_COLOR
    context.lineWidth = 1.5
    context.strokeRect(epochX, 2, epochWidth, traceHeight * 2)

    const axisY = 2 + traceHeight * 2
    const labelY = axisY + TIME_AXIS_HEIGHT
    const nDecimals = countDecimals(this.#epochLength)
    context.textAlign = 'center'
    for (let i = 0; i < epochsShown; i++) {
      const left = x + i * epochWidth
      const current = detail.left + i
      // start time
      context.fillStyle = MUTED_COLOR
      context.fillText(formatTime(current * this.#epochLength, nDecimals), left, axisY + 12)
      // label
      const { name, color, textColor } = this.#styles.get(labels[current]) ?? {
        name: 'Undefined',
        color: UNDEFINED_COLOR,
        textColor: '#ffffff',
      }
      context.fillStyle = color
      context.fillRect(left + 1, labelY, epochWidth - 2, LABEL_HEIGHT)
      context.fillStyle = textColor
      context.fillText(name, left + epochWidth / 2, labelY + LABEL_HEIGHT / 2, epochWidth - 8)
    }
    drawAxisLabel(context, 'State', labelY + LABEL_HEIGHT / 2)
  }

  #drawSignal(context: CanvasRenderingContext2D, index: number, rect: Rect): void {
    const { name, signal, display } = this.#signals[index]
    const { detail } = this.#state
    const samples = signal.read(
      detail.left * this.#samplesPerEpoch,
      (detail.right + 1) * this.#samplesPerEpoch,
    )
    const yScale = (display.scale * rect.height) / 2
    const middle = rect.y + rect.height / 2
    const yOffset = middle + display.center * yScale
    drawTrace(context, samples, rect, this.#canvas.pixelRatio, yScale, yOffset)
    drawFrame(context, rect)
    drawAxisLabel(context, name, middle)
  }
}
