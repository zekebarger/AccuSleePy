import {
  type BrainState,
  type Config,
  ConfigError,
  DEFAULT_CONFIG,
  formatConfig,
  getKeyboardOrder,
  parseConfig,
  type SettingsGroup,
  storeConfig,
  validateConfig,
} from './config'
import { getElement, getNextPosition } from './dom'
import { isLocal } from './local/server'
import { getStateColor } from './plots/colors'
import { download } from './save'

interface StateRow {
  digit: number
  enabled: HTMLInputElement
  name: HTMLInputElement
  isScored: HTMLInputElement
  frequency: HTMLInputElement
}

/** Add up frequencies without showing rounding errors, like 0.30000000000000004. */
const round = (value: number) => Number(value.toFixed(6))

/** The dialog for editing settings. They're stored in the browser, or in a file. */
export class SettingsDialog {
  readonly #dialog = document.querySelector<HTMLDialogElement>('#settings')!
  readonly #error = this.#dialog.querySelector<HTMLElement>('[role=alert]')!
  readonly #total = this.#dialog.querySelector<HTMLElement>('#frequency-total')!
  readonly #list = this.#dialog.querySelector<HTMLElement>('[role=listbox]')!
  /** The hosted app doesn't have every group. The arrow keys shouldn't select the hidden ones. */
  readonly #items = [...this.#list.querySelectorAll<HTMLElement>('[role=option]')].filter(
    (item) => isLocal() || !item.classList.contains('local-only'),
  )
  readonly #rows: StateRow[]
  readonly #onChange: (config: Config) => void
  #config: Config
  #group: SettingsGroup = 'general'
  /** settings from an imported file, which might include some that aren't shown */
  #draft: Config

  constructor(config: Config, onChange: (config: Config) => void) {
    this.#config = config
    this.#draft = config
    this.#onChange = onChange
    const digits = Array.from({ length: 10 }, (_, digit) => digit)
    digits.sort((a, b) => getKeyboardOrder(a) - getKeyboardOrder(b))
    this.#rows = digits.map((digit) => this.#createRow(digit))

    this.#list.addEventListener('click', (event) => {
      const item = (event.target as Element).closest<HTMLElement>('[role=option]')
      if (item) this.#selectItem(item)
    })
    this.#list.addEventListener('keydown', (event) => {
      const selected = this.#items.findIndex(({ dataset }) => dataset.group === this.#group)
      const position = getNextPosition(event.key, selected, this.#items.length)
      if (position === null) return
      this.#selectItem(this.#items[position])
      event.preventDefault()
    })

    const form = this.#dialog.querySelector('form')!
    form.addEventListener('submit', (event) => {
      event.preventDefault()
      this.#save()
    })
    form.addEventListener('input', () => this.#updateRows())
    this.#onClick('#cancel-settings', () => this.#dialog.close())
    this.#onClick('#reset-settings', () => this.#show(DEFAULT_CONFIG))
    this.#onClick('#export-settings', () => {
      const edited = this.#read()
      if (!edited) return
      download(formatConfig(edited), 'config.json', 'application/json').catch((error) =>
        this.#showError(error),
      )
    })
    const importInput = this.#dialog.querySelector<HTMLInputElement>('#import-settings')!
    importInput.addEventListener('change', async () => {
      const file = importInput.files?.[0]
      if (!file) return
      try {
        this.#show(parseConfig(await file.text()))
      } catch (error) {
        this.#showError(error)
      }
      // allow the same file to be chosen again
      importInput.value = ''
    })
  }

  /** @param group which settings to display first */
  open(group: SettingsGroup = 'general'): void {
    this.#show(this.#config)
    this.#selectGroup(group)
    this.#dialog.showModal()
    this.#dialog.scrollTop = 0
  }

  #selectItem(item: HTMLElement): void {
    this.#selectGroup(item.dataset.group as SettingsGroup)
  }

  /** Display a group of settings, and hide the others. */
  #selectGroup(group: SettingsGroup): void {
    this.#group = group
    for (const item of this.#items) {
      const isSelected = item.dataset.group === group
      item.setAttribute('aria-selected', String(isSelected))
      getElement(`settings-${item.dataset.group}`).hidden = !isSelected
      if (isSelected) this.#list.setAttribute('aria-activedescendant', item.id)
    }
  }

  #onClick(selector: string, action: () => void): void {
    this.#dialog.querySelector(selector)!.addEventListener('click', action)
  }

  #input(id: string): HTMLInputElement {
    return this.#dialog.querySelector<HTMLInputElement>(`#${id}`)!
  }

  #createRow(digit: number): StateRow {
    const row = this.#dialog.querySelector<HTMLTableSectionElement>('tbody')!.insertRow()
    const createInput = (type: string, label: string) => {
      const input = document.createElement('input')
      input.type = type
      input.setAttribute('aria-label', `${label} ${digit}`)
      return input
    }
    const enabled = createInput('checkbox', 'Use brain state')
    const name = createInput('text', 'Name of brain state')
    const isScored = createInput('checkbox', 'Automatically score brain state')
    const frequency = createInput('number', 'Typical frequency of brain state')
    Object.assign(frequency, { min: '0', max: '1', step: 'any' })
    const key = document.createElement('kbd')
    key.textContent = String(digit)
    key.style.borderBottomColor = getStateColor(digit)
    for (const element of [enabled, key, name, isScored, frequency]) {
      row.insertCell().append(element)
    }
    return { digit, enabled, name, isScored, frequency }
  }

  /** Display settings in the form, without storing them. */
  #show(config: Config): void {
    this.#draft = config
    this.#error.hidden = true
    const states = new Map(config.brain_states.map((state) => [state.digit, state]))
    for (const { digit, enabled, name, isScored, frequency } of this.#rows) {
      const state = states.get(digit)
      enabled.checked = state !== undefined
      name.value = state?.name ?? ''
      isScored.checked = state?.is_scored ?? false
      frequency.value = String(state?.frequency ?? 0)
    }
    this.#input('filter-order').valueAsNumber = config.emg_filter.order
    this.#input('filter-lower').valueAsNumber = config.emg_filter.bp_lower
    this.#input('filter-upper').valueAsNumber = config.emg_filter.bp_upper
    this.#input('default-epoch-length').valueAsNumber = config.default_epoch_length
    this.#input('default-epochs-shown').valueAsNumber = config.epochs_to_show
    this.#input('default-autoscroll').checked = config.autoscroll_state
    this.#input('default-only-undefined').checked = config.default_overwrite_setting
    this.#input('default-include-confidence').checked = config.save_confidence_setting
    this.#input('default-min-bout-length').valueAsNumber = config.default_min_bout_length
    this.#input('batch-size').valueAsNumber = config.hyperparameters.batch_size
    this.#input('learning-rate').valueAsNumber = config.hyperparameters.learning_rate
    this.#input('momentum').valueAsNumber = config.hyperparameters.momentum
    this.#input('training-epochs').valueAsNumber = config.hyperparameters.training_epochs
    this.#input('check-for-updates').checked = config.check_for_updates
    this.#updateRows()
  }

  #updateRows(): void {
    let total = 0
    for (const { enabled, name, isScored, frequency } of this.#rows) {
      name.disabled = !enabled.checked
      isScored.disabled = !enabled.checked
      frequency.disabled = !enabled.checked || !isScored.checked
      if (!frequency.disabled) total += frequency.valueAsNumber || 0
    }
    this.#total.textContent = String(round(total))
  }

  /** Get the settings in the form, or show what's wrong with them. */
  #read(): Config | null {
    // the desktop app stores brain states in this order
    const rows = [...this.#rows].sort((a, b) => a.digit - b.digit)
    const brainStates = rows
      .filter(({ enabled }) => enabled.checked)
      .map(
        ({ digit, name, isScored, frequency }): BrainState => ({
          name: name.value,
          digit,
          is_scored: isScored.checked,
          frequency: isScored.checked ? frequency.valueAsNumber : 0,
        }),
      )
    try {
      const config = validateConfig({
        ...this.#draft,
        brain_states: brainStates,
        emg_filter: {
          order: this.#input('filter-order').valueAsNumber,
          bp_lower: this.#input('filter-lower').valueAsNumber,
          bp_upper: this.#input('filter-upper').valueAsNumber,
        },
        default_epoch_length: this.#input('default-epoch-length').valueAsNumber,
        epochs_to_show: this.#input('default-epochs-shown').valueAsNumber,
        autoscroll_state: this.#input('default-autoscroll').checked,
        default_overwrite_setting: this.#input('default-only-undefined').checked,
        save_confidence_setting: this.#input('default-include-confidence').checked,
        default_min_bout_length: this.#input('default-min-bout-length').valueAsNumber,
        hyperparameters: {
          ...this.#draft.hyperparameters,
          batch_size: this.#input('batch-size').valueAsNumber,
          learning_rate: this.#input('learning-rate').valueAsNumber,
          momentum: this.#input('momentum').valueAsNumber,
          training_epochs: this.#input('training-epochs').valueAsNumber,
        },
        check_for_updates: this.#input('check-for-updates').checked,
      })
      this.#error.hidden = true
      return config
    } catch (error) {
      // the problem might be in a group that isn't visible
      if (error instanceof ConfigError && error.group !== this.#group) {
        this.#selectGroup(error.group)
        this.#dialog.scrollTop = 0
      }
      this.#showError(error)
      return null
    }
  }

  #save(): void {
    const config = this.#read()
    if (!config) return
    this.#config = config
    this.#onChange(config)
    try {
      storeConfig(config)
    } catch (error) {
      console.error(error)
      if (isLocal()) {
        this.#showError(
          `The settings couldn't be saved: ${error instanceof Error ? error.message : error}. ` +
            "They'll only be used until you close a recording or this window.",
        )
        return
      }
      this.#showError(
        "This browser didn't allow the settings to be stored. They'll be used until you close " +
          'this page. Export them if you want to use them again.',
      )
      return
    }
    this.#dialog.close()
  }

  #showError(error: unknown): void {
    this.#error.textContent = error instanceof Error ? error.message : String(error)
    this.#error.hidden = false
  }
}
