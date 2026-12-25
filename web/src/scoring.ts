import { type Config, UNDEFINED_LABEL } from './config'
import { getElement, showFilename } from './dom'
import { UpdateTimer } from './performance'
import { Detail } from './plots/detail'
import { Overview } from './plots/overview'
import type { RecoveryStore } from './recovery'
import { canOverwriteFiles, LabelSaver } from './save'
import { type Command, getCommand } from './shortcuts'
import { type Direction, type EpochRange, ScoringState } from './state'
import { onThemeChange } from './theme'
import type { PreparedRecording } from './worker/protocol'

/** Zoom out by this factor for each step of the scroll wheel */
const ZOOM_FACTOR = 1.1
/** Approximate size of one step of a scroll wheel, in pixels */
const WHEEL_STEP = 100
/** Pixels per unit of WheelEvent.deltaY, for each WheelEvent.deltaMode */
const WHEEL_UNITS = [1, 33, 400]
/** Changes made by each click on a button */
const BRIGHTNESS_FACTOR = 1.07
/** Movements shorter than this are clicks, not drags, in pixels */
const MIN_DRAG = 3
/** How long to show short messages, in milliseconds */
const MESSAGE_DURATION = 2500
/** How long to wait before describing the current epoch to screen readers */
const ANNOUNCEMENT_DELAY = 400

const UNSAVED = 'Unsaved changes'

const EEG = 0
const EMG = 1

function getWheelSteps(event: WheelEvent): number {
  return (event.deltaY * WHEEL_UNITS[event.deltaMode]) / WHEEL_STEP
}

/** The screen for viewing and labeling a recording */
export class ScoringScreen {
  readonly state: ScoringState
  readonly timer = new UpdateTimer()
  readonly #overview: Overview
  readonly #detail: Detail
  readonly #saver: LabelSaver
  readonly #recovery: RecoveryStore
  readonly #names: Map<number, string>
  readonly #status = getElement('save-status')
  readonly #message = getElement('message')
  readonly #announcement = getElement('announcement')
  readonly #epochsShown = getElement<HTMLInputElement>('epochs-shown')
  readonly #overlay = getElement<HTMLCanvasElement>('overlay')
  readonly #detailCanvas = getElement<HTMLCanvasElement>('detail')
  #saving = false
  /** whether labels were exported, which the user might have canceled */
  #exported = false
  #closing = false
  #storedVersion = 0
  /** the label that will be given to a range of epochs, if one is being chosen */
  #rangeLabel: number | null = null
  #messageTimer: ReturnType<typeof setTimeout> | undefined
  #announcementTimer: ReturnType<typeof setTimeout> | undefined
  /** when the first event that hasn't been displayed yet occurred */
  #pendingSince: number | null = null

  constructor(
    recording: PreparedRecording,
    config: Config,
    labelFilename: string,
    recovery: RecoveryStore,
  ) {
    const { brain_states: brainStates } = config
    this.state = new ScoringState(recording.labels, config.epochs_to_show, recording.confidence)
    this.state.autoscroll = config.autoscroll_state
    this.#names = new Map(brainStates.map(({ name, digit }) => [digit, name]))
    this.#names.set(UNDEFINED_LABEL, 'Undefined')
    this.#saver = new LabelSaver(labelFilename)
    this.#recovery = recovery
    const overview = getElement<HTMLCanvasElement>('overview')
    const brightnessControls = getElement('spectrogram-controls')
    this.#overview = new Overview(
      this.state,
      recording,
      brainStates,
      overview,
      this.#overlay,
      brightnessControls,
      getElement('zoom-controls'),
      getElement('confidence-score'),
    )
    const signalControls = [getElement('eeg-controls'), getElement('emg-controls')]
    this.#detail = new Detail(
      this.state,
      recording,
      brainStates,
      this.#detailCanvas,
      signalControls,
    )
    this.#showControlsOnHover(this.#overlay, (x, y) =>
      this.#overview.isOnSpectrogram(x, y) ? brightnessControls : null,
    )
    this.#showControlsOnHover(this.#detailCanvas, (x, y) => {
      const signal = this.#detail.getSignalAt(x, y)
      return signal === null ? null : signalControls[signal]
    })

    this.#connectControls()
    this.#connectSpectrogramOptions(recording.frequencyRanges)
    this.#connectOverview()
    this.#connectDetail()
    window.addEventListener('keydown', (event) => this.#onKeyDown(event))
    window.addEventListener('beforeunload', (event) => {
      if (this.state.hasUnsavedChanges && !this.#closing) event.preventDefault()
    })
    window.addEventListener('pagehide', () => recovery.flush())
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) recovery.flush()
    })

    // this also draws everything for the first time
    const observer = new ResizeObserver(() => this.#resize())
    observer.observe(overview)
    observer.observe(this.#detailCanvas)
    // the resolution can change without affecting the layout
    window.addEventListener('resize', () => this.#resize())
    // resizing also redraws everything
    onThemeChange(() => this.#resize())
  }

  /**
   * Go back to the start, even if there are unsaved changes.
   *
   * Reloading the page is the most reliable way to free the memory used by a recording.
   */
  close(): void {
    this.#closing = true
    location.reload()
  }

  /** Continue from labels that weren't saved last time. */
  restoreLabels(labels: Int8Array, confidence = this.state.confidence): void {
    this.state.replaceLabels(labels, confidence)
    this.#draw()
  }

  /** Use labels from a classification model. */
  applyScores(labels: Int8Array, confidence: Float64Array | null): void {
    this.state.replaceLabels(labels, confidence)
    this.#draw()
    this.#showMessage('Scoring is complete. Undo to go back to your previous labels.')
  }

  #connectControls(): void {
    const { state } = this
    const actions: Record<string, () => void> = {
      undo: () => this.#run({ type: 'undo' }),
      redo: () => this.#run({ type: 'redo' }),
      save: () => this.#run({ type: 'save' }),
      'zoom-in': () => this.#run({ type: 'zoom-in' }),
      'zoom-out': () => this.#run({ type: 'zoom-out' }),
      'zoom-reset': () => state.resetZoom(),
      brighter: () => this.#overview.adjustBrightness(1 / BRIGHTNESS_FACTOR),
      dimmer: () => this.#overview.adjustBrightness(BRIGHTNESS_FACTOR),
      'brightness-reset': () => this.#overview.resetBrightness(),
    }
    for (const [name, signal] of [
      ['eeg', EEG],
      ['emg', EMG],
    ] as const) {
      actions[`${name}-larger`] = () => this.#detail.zoomSignal(signal, ZOOM_FACTOR)
      actions[`${name}-smaller`] = () => this.#detail.zoomSignal(signal, 1 / ZOOM_FACTOR)
      actions[`${name}-reset`] = () => this.#detail.resetSignal(signal)
    }
    const screen = getElement('scoring')
    screen.addEventListener('click', (event) => {
      const target = event.target as Element
      const selector = 'button, input:is([type="checkbox"], [type="radio"])'
      const control = target.closest<HTMLElement>(selector)
      if (!control) {
        // Clicking a label also clicks its control, but WebKit reports that as if the keyboard
        // was used, and can focus the control afterward. So, wait until that's done.
        const labeled = target.closest('label')?.control
        if (labeled?.matches(selector)) setTimeout(() => labeled.blur())
        return
      }
      const action = actions[control.dataset.action ?? '']
      if (action) {
        action()
        this.#requestUpdate(event)
      }
      // After a control is used with the mouse, the space bar should go back to
      // moving between epochs. (detail is 0 if it was used with the keyboard)
      if (event.detail > 0) control.blur()
    })

    this.#connectEpochsShown()
    const autoscroll = getElement<HTMLInputElement>('autoscroll')
    autoscroll.checked = state.autoscroll
    autoscroll.addEventListener('change', () => {
      state.autoscroll = autoscroll.checked
    })
    const boundaries = getElement<HTMLInputElement>('boundaries')
    // Firefox remembers whether this was checked before the page was reloaded
    boundaries.checked = this.#detail.showBoundaries
    boundaries.addEventListener('change', (event) => {
      this.#detail.showBoundaries = boundaries.checked
      this.#requestUpdate(event)
    })
    if (!canOverwriteFiles()) getElement('save').textContent = 'Export labels'
  }

  /** Let the user choose which frequencies are in the spectrogram, and the scale of its colors. */
  #connectSpectrogramOptions(ranges: PreparedRecording['frequencyRanges']): void {
    const overview = this.#overview
    const allFrequencies = getElement<HTMLInputElement>('all-frequencies')
    const logScale = getElement<HTMLInputElement>('log-scale')
    // Firefox remembers which of these were checked before the page was reloaded
    getElement<HTMLInputElement>('default-frequencies').checked = true
    getElement<HTMLInputElement>('linear-scale').checked = true
    const rangeGroup = getElement('spectrogram-range')
    rangeGroup.addEventListener('change', (event) => {
      overview.showAllFrequencies = allFrequencies.checked
      this.#requestUpdate(event)
    })
    getElement('spectrogram-scale').addEventListener('change', (event) => {
      overview.useLogScale = logScale.checked
      this.#requestUpdate(event)
    })
    // the sampling rate limits the highest frequency
    const { maxFrequency } = ranges.all
    getElement('max-frequency').textContent = String(Number(maxFrequency.toFixed(1)))
    rangeGroup.hidden = maxFrequency <= ranges.default.maxFrequency
  }

  /** Let the user type the number of epochs in the lower plots, or use the field's arrows. */
  #connectEpochsShown(): void {
    const { state } = this
    const input = this.#epochsShown
    let usingKeyboard = false
    const showValue = () => {
      input.value = String(state.epochsShown)
    }
    showValue()
    input.addEventListener('pointerdown', () => {
      usingKeyboard = false
    })
    input.addEventListener('keydown', (event) => {
      usingKeyboard = true
      if (event.key === 'Escape') showValue()
      // go back to using the keyboard for scoring
      if (event.key === 'Escape' || event.key === 'Enter') input.blur()
    })
    input.addEventListener('change', (event) => {
      const count = input.valueAsNumber
      // use an odd number, so that the current epoch can be in the middle
      if (!Number.isNaN(count)) state.setEpochsShown(2 * Math.floor(count / 2) + 1)
      // it might have been invalid, or outside of the limits
      showValue()
      this.#requestUpdate(event)
      // after the arrows are clicked, number keys should label epochs again
      if (!usingKeyboard) input.blur()
    })
  }

  /**
   * Only show the buttons on top of a plot while the mouse is over it.
   *
   * @param getControls finds the buttons for a position on the canvas
   */
  #showControlsOnHover(
    canvas: HTMLCanvasElement,
    getControls: (x: number, y: number) => HTMLElement | null,
  ): void {
    let visible: HTMLElement | null = null
    const show = (controls: HTMLElement | null) => {
      if (controls === visible) return
      visible?.classList.remove('visible')
      controls?.classList.add('visible')
      visible = controls
    }
    const update = (event: PointerEvent) => {
      const { left, top } = canvas.getBoundingClientRect()
      show(getControls(event.clientX - left, event.clientY - top))
    }
    // the container is used because the buttons cover part of the canvas
    const container = canvas.parentElement!
    container.addEventListener('pointerdown', update)
    container.addEventListener('pointerup', update)
    container.addEventListener('pointermove', (event) => {
      // a drag can continue past the plot where it started
      if (event.buttons === 0) update(event)
    })
    container.addEventListener('pointerleave', (event) => {
      // touchscreens can't hover, so keep showing the buttons after a tap
      if (event.pointerType !== 'touch') show(null)
    })
  }

  /** Listen to the mouse in the upper plots. */
  #connectOverview(): void {
    const overlay = this.#overlay
    /** where the user started to drag, when labeling a range of epochs */
    let dragStart: { x: number; epoch: number } | null = null

    const getRange = (x: number): EpochRange | null => {
      if (dragStart === null || Math.abs(x - dragStart.x) < MIN_DRAG) return null
      // the keyboard can move the plots during a drag, so x might be a different epoch now
      const { epoch } = dragStart
      const current = this.#overview.getClosestEpoch(x)
      return { left: Math.min(epoch, current), right: Math.max(epoch, current) }
    }

    overlay.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return
      if (this.#rangeLabel !== null) {
        const x = event.offsetX
        dragStart = { x, epoch: this.#overview.getClosestEpoch(x) }
        overlay.setPointerCapture(event.pointerId)
        return
      }
      const epoch = this.#overview.getEpochAt(event.offsetX)
      if (epoch === null) return
      this.state.jump(epoch)
      this.#requestUpdate(event)
    })
    overlay.addEventListener('pointermove', (event) => {
      const label = this.#rangeLabel
      // the user can cancel during a drag
      const range = label === null ? null : getRange(event.offsetX)
      this.#overview.setSelection(range && label !== null ? { range, label } : null)
      this.#overview.setHover({ x: event.offsetX, y: event.offsetY })
      this.#requestUpdate(event)
    })
    overlay.addEventListener('pointerup', (event) => {
      const range = getRange(event.offsetX)
      dragStart = null
      if (this.#rangeLabel === null || !range) return
      this.state.setLabelRange(range, this.#rangeLabel)
      this.#stopLabelingRange()
      this.#requestUpdate(event)
    })
    overlay.addEventListener('pointercancel', (event) => {
      dragStart = null
      this.#overview.setSelection(null)
      this.#requestUpdate(event)
    })
    overlay.addEventListener('pointerleave', (event) => {
      this.#overview.setHover(null)
      this.#requestUpdate(event)
    })
    overlay.addEventListener(
      'wheel',
      (event) => {
        event.preventDefault()
        // it's easy to scroll by accident while dragging
        if (dragStart !== null) return
        this.state.zoom(ZOOM_FACTOR ** getWheelSteps(event))
        this.#requestUpdate(event)
      },
      { passive: false },
    )
  }

  /** Listen to the mouse in the lower plots. */
  #connectDetail(): void {
    const canvas = this.#detailCanvas
    let drag: { signal: number; y: number } | null = null

    canvas.addEventListener('pointerdown', (event) => {
      const signal = this.#detail.getSignalAt(event.offsetX, event.offsetY)
      if (event.button !== 0 || signal === null) return
      drag = { signal, y: event.offsetY }
      canvas.setPointerCapture(event.pointerId)
    })
    canvas.addEventListener('pointermove', (event) => {
      if (!drag) return
      this.#detail.panSignal(drag.signal, drag.y - event.offsetY)
      drag.y = event.offsetY
      this.#requestUpdate(event)
    })
    for (const type of ['pointerup', 'pointercancel']) {
      canvas.addEventListener(type, () => {
        drag = null
      })
    }
    canvas.addEventListener('dblclick', (event) => {
      const signal = this.#detail.getSignalAt(event.offsetX, event.offsetY)
      if (signal === null) return
      this.#detail.resetSignal(signal)
      this.#requestUpdate(event)
    })
    canvas.addEventListener('contextmenu', (event) => {
      event.preventDefault()
      drag = null
      this.#detail.showBoundaries = !this.#detail.showBoundaries
      getElement<HTMLInputElement>('boundaries').checked = this.#detail.showBoundaries
      this.#requestUpdate(event)
    })
    canvas.addEventListener(
      'wheel',
      (event) => {
        const signal = this.#detail.getSignalAt(event.offsetX, event.offsetY)
        if (signal === null) return
        event.preventDefault()
        // scrolling up makes the signal larger
        this.#detail.zoomSignal(signal, ZOOM_FACTOR ** -getWheelSteps(event))
        this.#requestUpdate(event)
      },
      { passive: false },
    )
  }

  #onKeyDown(event: KeyboardEvent): void {
    if (document.querySelector('dialog[open]')) return
    // let the space bar activate buttons
    const target = event.target as Element
    if (event.key === ' ' && target.closest('button, input, summary')) return
    // let the arrow keys choose between radio buttons
    if (event.key.startsWith('Arrow') && target.matches('[type="radio"]')) return

    const command = getCommand(event)
    if (!command) return
    // most shortcuts are also used to edit numbers
    if (event.target === this.#epochsShown && command.type !== 'save') return
    if ('label' in command && !this.#names.has(command.label)) return
    // otherwise, let the browser close the menu
    if (command.type === 'cancel' && this.#rangeLabel === null) return
    event.preventDefault()
    // it only makes sense to do these once if the key is held down
    if (event.repeat && ['save', 'label-range'].includes(command.type)) return
    this.#run(command)
    this.#requestUpdate(event)
  }

  #run(command: Command): void {
    const { state } = this
    const directionName = (direction: Direction) => (direction === 1 ? 'later' : 'earlier')
    switch (command.type) {
      case 'step':
        state.step(command.direction)
        break
      case 'jump-different':
        if (!state.jumpToDifferent(command.direction)) {
          this.#showMessage(`All ${directionName(command.direction)} epochs have the same label`)
        }
        break
      case 'jump-undefined':
        if (!state.jumpToUndefined(command.direction)) {
          this.#showMessage(`There are no ${directionName(command.direction)} undefined epochs`)
        }
        break
      case 'label':
        state.setLabel(command.label)
        break
      case 'label-range':
        this.#startLabelingRange(command.label)
        break
      case 'cancel':
        this.#stopLabelingRange()
        break
      case 'undo':
        if (!state.undo()) this.#showMessage('There is nothing to undo')
        break
      case 'redo':
        if (!state.redo()) this.#showMessage('There is nothing to redo')
        break
      case 'zoom-in':
        state.zoom(1 / ZOOM_FACTOR)
        break
      case 'zoom-out':
        state.zoom(ZOOM_FACTOR)
        break
      case 'save':
        void this.#save()
        break
    }
  }

  /** Let the user choose a range of epochs to label. */
  #startLabelingRange(label: number): void {
    this.#rangeLabel = label
    this.#overlay.classList.add('labeling')
    // the menu would cover part of the plots
    getElement('options').hidePopover()
    const name = this.#names.get(label)
    this.#showMessage(`Drag across the plots to label epochs as ${name}. Press Escape to cancel.`, {
      persistent: true,
    })
  }

  #stopLabelingRange(): void {
    this.#rangeLabel = null
    this.#overview.setSelection(null)
    this.#overlay.classList.remove('labeling')
    this.#message.hidden = true
  }

  #showMessage(text: string, { persistent = false } = {}): void {
    // don't hide the instructions for labeling a range of epochs
    if (!persistent && this.#rangeLabel !== null) return
    clearTimeout(this.#messageTimer)
    this.#message.textContent = text
    this.#message.hidden = false
    if (persistent) return
    this.#messageTimer = setTimeout(() => {
      this.#message.hidden = true
    }, MESSAGE_DURATION)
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

    const { state } = this
    this.#announce(`Epoch ${state.epoch + 1}, ${this.#names.get(state.labels[state.epoch])}`)

    // these can still be focused, so the keyboard doesn't lose its place
    getElement('undo').setAttribute('aria-disabled', String(!state.canUndo))
    getElement('redo').setAttribute('aria-disabled', String(!state.canRedo))

    this.#handleLabelChanges()
  }

  /** If any labels changed, store a copy and show whether they're saved. */
  #handleLabelChanges(): void {
    if (this.state.labelVersion === this.#storedVersion) return
    this.#storedVersion = this.state.labelVersion
    this.#updateRecovery()
    if (!this.#saving) this.#updateUnsavedStatus()
  }

  /**
   * Store a copy of the labels soon, or delete it if they were saved.
   *
   * After labels are exported, we keep the copy, because the user might have canceled the
   * download. It's deleted when they open the recording with the exported file.
   */
  #updateRecovery(): void {
    const { state } = this
    this.#recovery.schedule(() => (state.hasUnsavedChanges || this.#exported ? state : null))
  }

  /** Describe the current epoch to screen readers, after the user stops moving. */
  #announce(text: string): void {
    clearTimeout(this.#announcementTimer)
    this.#announcementTimer = setTimeout(() => {
      if (this.#announcement.textContent !== text) this.#announcement.textContent = text
    }, ANNOUNCEMENT_DELAY)
  }

  /** Show whether there are unsaved changes, without hiding messages about saving. */
  #updateUnsavedStatus(): void {
    if (this.state.hasUnsavedChanges) this.#setStatus(UNSAVED)
    else if (this.#status.textContent === UNSAVED) this.#setStatus('')
  }

  #setStatus(text: string): void {
    if (this.#status.textContent !== text) this.#status.textContent = text
  }

  async #save(): Promise<void> {
    if (this.#saving) return
    // otherwise, the next update could hide a message about saving
    this.#handleLabelChanges()
    this.#saving = true
    const labels = this.state.labels.slice()
    const { confidence } = this.state
    try {
      const message = await this.#saver.save(labels, confidence)
      if (message !== null) {
        this.state.markSaved(labels, confidence)
        this.#exported = !canOverwriteFiles()
        this.#updateRecovery()
        this.#recovery.flush()
        this.#setStatus(message)
        const { filename } = this.#saver
        if (filename !== null) showFilename('label-name', filename)
        if (this.#exported) getElement('export-notice').hidden = false
      }
    } catch (error) {
      console.error(error)
      this.#setStatus(`Couldn't save: ${error instanceof Error ? error.message : error}`)
      return
    } finally {
      this.#saving = false
    }
    // labels might have changed while the file was being saved
    this.#updateUnsavedStatus()
  }
}
