import { type BrainState, UNDEFINED_LABEL } from '../config'
import type { EpochRange } from '../state'
import { drawAxisLabel, drawFrame, type Rect } from './canvas'
import { formatRGB, getStateColor, palette } from './colors'

/** Height of text in the brain state plots, in pixels */
export const MIN_ROW_HEIGHT = 13

/**
 * Plot labels, with a separate row for each brain state.
 *
 * This makes transitions easier to notice while scrolling. The labels appear to
 * move up or down, instead of only changing color.
 */
export function drawLabels(
  context: CanvasRenderingContext2D,
  rect: Rect,
  { left, right }: EpochRange,
  labels: Int8Array,
  brainStates: readonly BrainState[],
  pixelRatio: number,
): void {
  const nEpochs = right - left + 1
  const rowHeight = rect.height / brainStates.length
  const rowByDigit = new Map(brainStates.map(({ digit }, row) => [digit, row]))

  // When there are multiple epochs per pixel, show every brain state that
  // occurs there. Otherwise, short bouts could be hidden.
  const nColumns = Math.min(nEpochs, Math.ceil(rect.width * pixelRatio))
  const undefinedRow = brainStates.length
  const statesInColumn = new Uint16Array(nColumns)
  for (let epoch = left; epoch <= right; epoch++) {
    const label = labels[epoch]
    const row = label === UNDEFINED_LABEL ? undefinedRow : rowByDigit.get(label)!
    statesInColumn[Math.floor(((epoch - left) * nColumns) / nEpochs)] |= 1 << row
  }

  context.fillStyle = formatRGB(palette.background)
  context.fillRect(rect.x, rect.y, rect.width, rect.height)
  const columnWidth = rect.width / nColumns
  const drawRow = (row: number, y: number, height: number, color: string) => {
    context.fillStyle = color
    const bit = 1 << row
    for (let column = 0; column < nColumns; column++) {
      if (!(statesInColumn[column] & bit)) continue
      const start = column
      while (column + 1 < nColumns && statesInColumn[column + 1] & bit) column++
      const width = (column + 1 - start) * columnWidth
      context.fillRect(rect.x + start * columnWidth, y, width, height)
    }
  }
  const rowsPerName = Math.ceil((MIN_ROW_HEIGHT - 2) / rowHeight)
  drawRow(undefinedRow, rect.y, rect.height, palette.undefined)
  brainStates.forEach(({ name, digit }, row) => {
    // the first brain state is at the bottom
    const y = rect.y + rect.height - (row + 1) * rowHeight
    drawRow(row, y, rowHeight, getStateColor(digit))
    // if there still isn't enough space, only show some of the names
    if (row % rowsPerName !== 0) return
    drawAxisLabel(context, name, y + rowHeight / 2)
    context.textAlign = 'left'
    context.fillText(String(digit), rect.x + rect.width + 6, y + rowHeight / 2)
  })
  drawFrame(context, rect)
}
