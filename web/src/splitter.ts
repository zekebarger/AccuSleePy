import { getElement } from './dom'

/**
 * Let the user move the handle between the upper and lower plots.
 *
 * This isn't remembered, so opening another recording restores the original heights.
 */
export function connectSplitter(): void {
  const handle = getElement('splitter')
  const upper = getElement('overview-container')
  const lower = getElement('detail-container')
  /** where a drag started, and the height of the upper plots at the time */
  let drag: { y: number; height: number } | null = null

  const setUpperHeight = (height: number) => {
    const total = upper.offsetHeight + lower.offsetHeight
    const min = Number.parseFloat(getComputedStyle(upper).minHeight)
    const max = total - Number.parseFloat(getComputedStyle(lower).minHeight)
    const newHeight = Math.max(Math.min(height, max), min)
    // these are proportions, so they still work if the size of the window changes
    upper.style.flexGrow = String(newHeight)
    lower.style.flexGrow = String(total - newHeight)
  }

  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return
    drag = { y: event.clientY, height: upper.offsetHeight }
    handle.setPointerCapture(event.pointerId)
  })
  handle.addEventListener('pointermove', (event) => {
    if (drag) setUpperHeight(drag.height + event.clientY - drag.y)
  })
  for (const type of ['pointerup', 'pointercancel']) {
    handle.addEventListener(type, () => {
      drag = null
    })
  }
}
