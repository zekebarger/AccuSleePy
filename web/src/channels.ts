// Lets the user choose which channels in an EDF file are the EEG and EMG

import type { AppFile, Backend, ChannelInfo } from './backend'
import { getElement } from './dom'
import type { ChannelChoice } from './readers/edf'
import { getStorage } from './storage'

const STORAGE_KEY = 'accusleepy.edf-channels'

/** Names of the channels that were used last time */
export interface ChannelNames {
  eeg: string
  emg: string
}

const PATTERNS = { eeg: /eeg/i, emg: /emg/i }

/**
 * Guess which channel to use for a signal.
 *
 * @param previous name of the channel that was used last time, if there is one
 * @returns the channel's position, or -1 if it isn't clear
 */
export function guessChannel(
  channels: Pick<ChannelInfo, 'label'>[],
  signal: keyof ChannelChoice,
  previous?: string,
): number {
  const index = channels.findIndex(({ label }) => label === previous)
  if (index !== -1) return index
  return channels.findIndex(({ label }) => PATTERNS[signal].test(label))
}

/**
 * Find a channel that the user chose before, from its name in a list of recordings.
 *
 * @returns the channel's position, or null if it's gone or if several have that name. Guessing could
 * use the wrong signal without the user noticing.
 */
export function findChannel(channels: Pick<ChannelInfo, 'label'>[], name: string): number | null {
  const matches = channels.flatMap(({ label }, i) => (label === name ? [i] : []))
  return matches.length === 1 ? matches[0] : null
}

/** Get the names of the channels that were used last time, if there are any. */
export function loadChannelNames(): Partial<ChannelNames> {
  try {
    return JSON.parse(getStorage().getItem(STORAGE_KEY) ?? '{}') ?? {}
  } catch {
    // storage can be disabled
    return {}
  }
}

/** Select channels with these names next time. */
export function storeChannelNames(names: ChannelNames): void {
  try {
    getStorage().setItem(STORAGE_KEY, JSON.stringify(names))
  } catch (error) {
    console.warn("Couldn't remember the channels:", error)
  }
}

/** Describe a channel, e.g. "EEG Fpz-Cz (256 Hz, uV)". */
export function describeChannel({ label, unit, samplingRate }: ChannelInfo): string {
  const rate = `${Number(samplingRate.toFixed(2))} Hz`
  return `${label} (${unit ? `${rate}, ${unit}` : rate})`
}

/** Menus that replace the sampling rate if the recording is an EDF file */
export class ChannelPicker {
  readonly #container = getElement('channels')
  readonly #menus = {
    eeg: getElement<HTMLSelectElement>('eeg-channel'),
    emg: getElement<HTMLSelectElement>('emg-channel'),
  }
  readonly #samplingRate = getElement<HTMLInputElement>('sampling-rate')
  readonly #backend: Backend
  #channels: ChannelInfo[] | null = null
  #file: AppFile | undefined
  /** resolves when the menus match the file that was selected most recently */
  ready: Promise<void> = Promise.resolve()

  constructor(backend: Backend) {
    this.#backend = backend
  }

  /** Update the menus after the user selects a recording. */
  setFile(file: AppFile | undefined): void {
    this.#file = file
    this.ready = this.#update(file)
  }

  async #update(file: AppFile | undefined): Promise<void> {
    let channels: ChannelInfo[] | null = null
    try {
      if (file) channels = await this.#backend.readChannels(file)
    } catch (error) {
      // this will be reported when we try to open the file
      console.warn("Couldn't read the header:", error)
    }
    // the user might have selected another file while we were reading this one
    if (file !== this.#file) return this.ready

    this.#channels = channels
    const names = loadChannelNames()
    for (const signal of ['eeg', 'emg'] as const) {
      const menu = this.#menus[signal]
      const placeholder = new Option('Choose a channel', '')
      const options = (channels ?? []).map(
        (channel, i) => new Option(describeChannel(channel), `${i}`),
      )
      menu.replaceChildren(placeholder, ...options)
      // the placeholder is first
      menu.selectedIndex = channels ? guessChannel(channels, signal, names[signal]) + 1 : 0
      menu.disabled = !channels
    }
    this.#container.hidden = !channels
    // hidden fields still have to be valid, unless they're disabled
    this.#samplingRate.disabled = channels !== null
    this.#samplingRate.closest('label')!.hidden = channels !== null
  }

  /** The channels that are selected, or null if the recording isn't an EDF file */
  get choice(): ChannelChoice | null {
    if (!this.#channels) return null
    return { eeg: Number(this.#menus.eeg.value), emg: Number(this.#menus.emg.value) }
  }

  /** Select channels with the same names next time. */
  remember(): void {
    const { choice } = this
    if (!choice || !this.#channels) return
    storeChannelNames({
      eeg: this.#channels[choice.eeg].label,
      emg: this.#channels[choice.emg].label,
    })
  }
}
