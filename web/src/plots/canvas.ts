export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

export const TEXT_COLOR = '#30343b'
export const MUTED_COLOR = '#6b7280'
export const FRAME_COLOR = '#c9cdd4'
export const TRACE_COLOR = '#22262d'
export const MARKER_COLOR = '#d6204e'
export const FONT = '12px system-ui, sans-serif'

/** space for labels on either side of every plot */
export const LEFT_MARGIN = 88
export const RIGHT_MARGIN = 20
/** space above the buttons on a plot */
export const CONTROLS_MARGIN = 6

/** A canvas that matches the size of its container and the screen's resolution */
export class Canvas {
  readonly context: CanvasRenderingContext2D
  readonly element: HTMLCanvasElement
  /** size in CSS pixels */
  width = 0
  height = 0
  pixelRatio = 1

  constructor(element: HTMLCanvasElement) {
    const context = element.getContext('2d')
    if (!context) throw new Error("This browser doesn't support 2D canvases")
    this.element = element
    this.context = context
  }

  resize(): void {
    this.width = this.element.clientWidth
    this.height = this.element.clientHeight
    this.pixelRatio = window.devicePixelRatio || 1
    this.element.width = Math.round(this.width * this.pixelRatio)
    this.element.height = Math.round(this.height * this.pixelRatio)
  }

  /** Erase everything, and get ready to draw using CSS pixels. */
  clear(): CanvasRenderingContext2D {
    this.context.setTransform(this.pixelRatio, 0, 0, this.pixelRatio, 0, 0)
    this.context.clearRect(0, 0, this.width, this.height)
    this.context.font = FONT
    this.context.textBaseline = 'middle'
    return this.context
  }
}

export function drawFrame(context: CanvasRenderingContext2D, rect: Rect): void {
  context.strokeStyle = FRAME_COLOR
  context.lineWidth = 1
  context.strokeRect(rect.x - 0.5, rect.y - 0.5, rect.width + 1, rect.height + 1)
}

/** Shorten text until it fits, instead of squeezing the letters together. */
export function truncate(
  text: string,
  maxWidth: number,
  measure: (text: string) => number,
): string {
  if (measure(text) <= maxWidth) return text
  let length = text.length - 1
  while (length > 1 && measure(`${text.slice(0, length).trimEnd()}…`) > maxWidth) length--
  return `${text.slice(0, length).trimEnd()}…`
}

/** Write text to the left of a plot. */
export function drawAxisLabel(
  context: CanvasRenderingContext2D,
  text: string,
  y: number,
  color = TEXT_COLOR,
): void {
  context.textAlign = 'right'
  context.fillStyle = color
  const label = truncate(text, LEFT_MARGIN - 12, (part) => context.measureText(part).width)
  context.fillText(label, LEFT_MARGIN - 8, y)
}

/** Format a time as hh:mm:ss, with decimals only if they're needed. */
export function formatTime(seconds: number, nDecimals = 0): string {
  const scale = 10 ** nDecimals
  const rounded = Math.round(seconds * scale) / scale
  const hours = Math.floor(rounded / 3600)
  const minutes = Math.floor(rounded / 60) % 60
  const rest = (rounded % 60).toFixed(nDecimals)
  return [
    String(hours).padStart(2, '0'),
    String(minutes).padStart(2, '0'),
    rest.padStart(nDecimals > 0 ? 3 + nDecimals : 2, '0'),
  ].join(':')
}

/** How many decimals (up to 2) are needed to display multiples of a duration */
export function countDecimals(seconds: number): number {
  if (Number.isInteger(seconds)) return 0
  return Number.isInteger(Math.round(seconds * 1e6) / 1e5) ? 1 : 2
}
