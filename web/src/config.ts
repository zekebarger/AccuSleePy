// Settings, in the same format as the desktop app's config.json
import defaults from '../../accusleepy/default_config.json'
import { isLocal, storeLocalConfig } from './local/server'
import { getStorage } from './storage'

export interface BrainState {
  name: string
  /** used as a keyboard shortcut, and to represent the state in label files */
  digit: number
  /** whether a classification model should score this state */
  is_scored: boolean
  /** typical relative frequency, between 0 and 1 */
  frequency: number
}

export interface EmgFilter {
  order: number
  bp_lower: number
  bp_upper: number
}

/** Settings for training models */
export interface Hyperparameters {
  batch_size: number
  learning_rate: number
  momentum: number
  /** number of times to go through the training data */
  training_epochs: number
}

/**
 * The settings used by this app. Files from the desktop app contain others,
 * which are kept so that they can be exported.
 */
export interface Config {
  brain_states: BrainState[]
  default_epoch_length: number
  emg_filter: EmgFilter
  epochs_to_show: number
  autoscroll_state: boolean
  /** options for automatic scoring. The first one is whether to only overwrite undefined epochs. */
  default_overwrite_setting: boolean
  save_confidence_setting: boolean
  /** seconds */
  default_min_bout_length: number
  hyperparameters: Hyperparameters
  /** only used by the native window */
  check_for_updates: boolean
  [other: string]: unknown
}

/** Settings that affect how recordings are processed. This is passed to Python as JSON. */
export type WorkerConfig = Pick<Config, 'brain_states' | 'emg_filter' | 'epochs_to_show'>

export const UNDEFINED_LABEL = -1
export const DEFAULT_CONFIG: Config = defaults
export const MIN_EPOCHS_SHOWN = 3
/** Labels needed for each scored brain state. This is also in accusleepy/constants.py. */
export const MIN_EPOCHS_PER_STATE = 3
export const MAX_FILTER_ORDER = 10

const STORAGE_KEY = 'accusleepy.config'

/** Get the position of a digit on a keyboard: 1234567890 */
export function getKeyboardOrder(digit: number): number {
  return (digit + 9) % 10
}

/** Groups of settings in the dialog. The IDs of their panels in index.html start with "settings-". */
export type SettingsGroup = 'general' | 'states' | 'filter' | 'scoring' | 'training' | 'updates'

/** An explanation of what's wrong with a setting, and which group it's in */
export class ConfigError extends Error {
  readonly group: SettingsGroup

  constructor(message: string, group: SettingsGroup) {
    super(message)
    this.group = group
  }
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

/** Check a value from a file, or explain what's wrong with it. */
function check<T>(value: unknown, valid: boolean, group: SettingsGroup, message: string): T {
  if (!valid) throw new ConfigError(message, group)
  return value as T
}

function parseBrainStates(value: unknown): BrainState[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new ConfigError('There must be at least one brain state', 'states')
  }
  const states = value.map((state: unknown): BrainState => {
    if (!isRecord(state))
      throw new ConfigError("The brain states aren't in the expected format", 'states')
    const digit = check<number>(
      state.digit,
      Number.isInteger(state.digit) && Number(state.digit) >= 0 && Number(state.digit) <= 9,
      'states',
      'Each brain state needs a digit from 0 to 9',
    )
    const name = typeof state.name === 'string' ? state.name.trim() : ''
    if (name === '') throw new ConfigError(`Brain state ${digit} needs a name`, 'states')
    const isScored = check<boolean>(
      state.is_scored,
      typeof state.is_scored === 'boolean',
      'states',
      `It's not clear whether ${name} should be scored automatically`,
    )
    const frequency = check<number>(
      state.frequency,
      typeof state.frequency === 'number' && state.frequency >= 0 && state.frequency <= 1,
      'states',
      `The typical frequency of ${name} must be between 0 and 1`,
    )
    return { name, digit, is_scored: isScored, frequency }
  })
  if (new Set(states.map(({ digit }) => digit)).size < states.length) {
    throw new ConfigError('Each brain state needs a different digit', 'states')
  }
  if (new Set(states.map(({ name }) => name)).size < states.length) {
    throw new ConfigError('Each brain state needs a different name', 'states')
  }
  const total = states.reduce((sum, state) => sum + (state.is_scored ? state.frequency : 0), 0)
  if (Math.abs(total - 1) > 1e-6) {
    throw new ConfigError(
      'The typical frequencies of states that are scored automatically must add up to 1. ' +
        `Now, they add up to ${Number(total.toFixed(4))}.`,
      'states',
    )
  }
  return states
}

function parseFilter(value: unknown): EmgFilter {
  if (!isRecord(value))
    throw new ConfigError("The EMG filter isn't in the expected format", 'filter')
  const { order, bp_lower: lower, bp_upper: upper } = value
  return {
    order: check(
      order,
      Number.isInteger(order) && Number(order) >= 1 && Number(order) <= MAX_FILTER_ORDER,
      'filter',
      `The EMG filter order must be a whole number from 1 to ${MAX_FILTER_ORDER}`,
    ),
    bp_lower: check(
      lower,
      typeof lower === 'number' && lower > 0,
      'filter',
      'The lower cutoff of the EMG filter must be higher than 0 Hz',
    ),
    bp_upper: check(
      upper,
      typeof upper === 'number' && Number.isFinite(upper) && upper > Number(lower),
      'filter',
      'The upper cutoff of the EMG filter must be higher than the lower one',
    ),
  }
}

function parseHyperparameters(value: unknown): Hyperparameters {
  if (!isRecord(value))
    throw new ConfigError("The hyperparameters aren't in the expected format", 'training')
  const parameters = { ...DEFAULT_CONFIG.hyperparameters, ...value }
  const { batch_size, learning_rate, momentum, training_epochs } = parameters
  // these are the same limits as in the desktop app
  check(
    batch_size,
    Number.isInteger(batch_size) && batch_size >= 1 && batch_size <= 9999,
    'training',
    'The batch size must be a whole number from 1 to 9999',
  )
  check(
    learning_rate,
    typeof learning_rate === 'number' && learning_rate > 0 && learning_rate < 100,
    'training',
    'The learning rate must be between 0 and 100',
  )
  check(
    momentum,
    typeof momentum === 'number' && momentum >= 0 && momentum < 1,
    'training',
    'The momentum must be at least 0, and less than 1',
  )
  check(
    training_epochs,
    Number.isInteger(training_epochs) && training_epochs >= 1,
    'training',
    'The number of training epochs must be a whole number, and at least 1',
  )
  return parameters
}

/** Check settings, using defaults for any that are missing. */
export function validateConfig(value: unknown): Config {
  if (!isRecord(value) || !('brain_states' in value)) {
    throw new Error("This doesn't look like an AccuSleePy settings file")
  }
  const config: Record<string, unknown> = { ...DEFAULT_CONFIG, ...value }
  const {
    default_epoch_length: epochLength,
    epochs_to_show: epochsShown,
    default_min_bout_length: minBoutLength,
  } = config
  return {
    ...config,
    brain_states: parseBrainStates(config.brain_states),
    emg_filter: parseFilter(config.emg_filter),
    default_epoch_length: check(
      epochLength,
      typeof epochLength === 'number' && Number.isFinite(epochLength) && epochLength > 0,
      'general',
      'The epoch length must be higher than 0',
    ),
    epochs_to_show: check(
      epochsShown,
      Number.isInteger(epochsShown) && Number(epochsShown) >= MIN_EPOCHS_SHOWN,
      'general',
      `The number of epochs to show must be a whole number, and at least ${MIN_EPOCHS_SHOWN}`,
    ),
    autoscroll_state: Boolean(config.autoscroll_state),
    default_overwrite_setting: Boolean(config.default_overwrite_setting),
    save_confidence_setting: Boolean(config.save_confidence_setting),
    default_min_bout_length: check(
      minBoutLength,
      typeof minBoutLength === 'number' && Number.isFinite(minBoutLength) && minBoutLength >= 0,
      'scoring',
      'The minimum bout length must be a number',
    ),
    hyperparameters: parseHyperparameters(config.hyperparameters),
    check_for_updates: Boolean(config.check_for_updates),
  }
}

export function parseConfig(text: string): Config {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new Error("This doesn't look like an AccuSleePy settings file")
  }
  return validateConfig(value)
}

export function formatConfig(config: Config): string {
  return `${JSON.stringify(config, null, 4)}\n`
}

/** Get the settings that were stored, or null if there aren't any. */
function readStoredConfig(): string | null {
  // the native window uses the same file as the Qt interface
  if (isLocal()) return globalThis.accusleepyConfig ?? null
  try {
    return getStorage().getItem(STORAGE_KEY)
  } catch (error) {
    // storage can be disabled
    console.warn("Couldn't look for settings:", error)
    return null
  }
}

/**
 * Get the settings that were stored, or the defaults.
 *
 * @param onProblem called with an explanation if there are settings that aren't valid
 */
export function loadConfig(onProblem: (message: string) => void = () => {}): Config {
  const text = readStoredConfig()
  if (text === null) return DEFAULT_CONFIG
  try {
    return parseConfig(text)
  } catch (error) {
    console.warn('Using the default settings:', error)
    onProblem(error instanceof Error ? error.message : String(error))
    return DEFAULT_CONFIG
  }
}

/** Store settings for next time. This throws an error if that isn't possible. */
export function storeConfig(config: Config): void {
  if (isLocal()) storeLocalConfig(formatConfig(config))
  else getStorage().setItem(STORAGE_KEY, JSON.stringify(config))
}
