import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  type Config,
  ConfigError,
  DEFAULT_CONFIG,
  formatConfig,
  loadConfig,
  parseConfig,
  storeConfig,
} from '../../src/config'

const [rem, wake, nrem] = DEFAULT_CONFIG.brain_states
const parse = (changes: object) => parseConfig(JSON.stringify({ ...DEFAULT_CONFIG, ...changes }))

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('settings', () => {
  it('can be read after they are exported', () => {
    expect(parseConfig(formatConfig(DEFAULT_CONFIG))).toEqual(DEFAULT_CONFIG)
  })

  it('keep values that are only used by the desktop app', () => {
    expect(parse({ delete_training_images: false }).delete_training_images).toBe(false)
  })

  it('use defaults for missing values, like the desktop app', () => {
    const { brain_states, default_epoch_length } = DEFAULT_CONFIG
    const config = parseConfig(JSON.stringify({ brain_states, default_epoch_length: 4 }))
    expect(config).toEqual({ ...DEFAULT_CONFIG, default_epoch_length: 4 })
    expect(default_epoch_length).toBe(2.5)
  })

  it('use defaults for missing hyperparameters', () => {
    expect(parse({ hyperparameters: { batch_size: 7 } }).hyperparameters).toEqual({
      ...DEFAULT_CONFIG.hyperparameters,
      batch_size: 7,
    })
  })

  it('allow rounding error in frequencies', () => {
    const states = [0.7, 0.2, 0.1].map((frequency, digit) => ({
      name: String(digit),
      digit,
      is_scored: true,
      frequency,
    }))
    expect(parse({ brain_states: states }).brain_states).toEqual(states)
  })

  it.each([
    [{ brain_states: [] }, 'at least one'],
    [{ brain_states: [rem, wake] }, 'add up to 1. Now, they add up to 0.45'],
    [{ brain_states: [rem, wake, { ...nrem, digit: 1 }] }, 'different digit'],
    [{ brain_states: [rem, wake, { ...nrem, name: ' REM ' }] }, 'different name'],
    [{ brain_states: [rem, wake, { ...nrem, name: ' ' }] }, 'Brain state 3 needs a name'],
    [{ brain_states: [rem, wake, { ...nrem, digit: 10 }] }, 'from 0 to 9'],
    [{ brain_states: [rem, wake, { ...nrem, frequency: null }] }, 'between 0 and 1'],
    [{ emg_filter: { order: 8, bp_lower: 50, bp_upper: 20 } }, 'higher than the lower'],
    [{ emg_filter: { order: 8, bp_lower: 0, bp_upper: 20 } }, 'higher than 0'],
    [{ emg_filter: { order: 0.5, bp_lower: 10, bp_upper: 20 } }, 'order'],
    [{ default_epoch_length: 0 }, 'epoch length'],
    [{ hyperparameters: 5 }, 'expected format'],
    [{ hyperparameters: { batch_size: 1.5 } }, 'batch size'],
    [{ hyperparameters: { learning_rate: 0 } }, 'learning rate'],
    [{ hyperparameters: { learning_rate: '0.1' } }, 'learning rate'],
    [{ hyperparameters: { momentum: 1 } }, 'momentum'],
    [{ hyperparameters: { training_epochs: 0 } }, 'training epochs'],
    [{ epochs_to_show: 1 }, 'at least 3'],
  ])('are checked (%#)', (changes, message) => {
    expect(() => parse(changes)).toThrow(message)
  })

  it.each([
    [{ brain_states: [] }, 'states'],
    [{ brain_states: [rem, wake] }, 'states'],
    [{ emg_filter: { order: 8, bp_lower: 50, bp_upper: 20 } }, 'filter'],
    [{ default_epoch_length: 0 }, 'general'],
    [{ epochs_to_show: 1 }, 'general'],
    [{ default_min_bout_length: -1 }, 'scoring'],
    [{ hyperparameters: { momentum: 1 } }, 'training'],
  ])('have errors that say which group they are in (%#)', (changes, group) => {
    let error: unknown
    try {
      parse(changes)
    } catch (caught) {
      error = caught
    }
    expect(error).toBeInstanceOf(ConfigError)
    expect((error as ConfigError).group).toBe(group)
  })

  it.each(['', '[]', '{}', '{"recording_list": []}', 'brain_state\n1'])(
    'reject other files (%#)',
    (text) => {
      expect(() => parseConfig(text)).toThrow("doesn't look like")
    },
  )

  it('are stored in the browser', () => {
    const items = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => items.get(key) ?? null,
      setItem: (key: string, value: string) => items.set(key, value),
    })
    expect(loadConfig()).toEqual(DEFAULT_CONFIG)
    const config: Config = { ...DEFAULT_CONFIG, default_epoch_length: 10 }
    storeConfig(config)
    expect(loadConfig()).toEqual(config)
  })

  it('come from config.json in the native window', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.stubGlobal('accusleepyItems', {})
    vi.stubGlobal('accusleepyConfig', null)
    const onProblem = vi.fn()
    expect(loadConfig(onProblem)).toEqual(DEFAULT_CONFIG)
    vi.stubGlobal('accusleepyConfig', formatConfig({ ...DEFAULT_CONFIG, epochs_to_show: 9 }))
    expect(loadConfig(onProblem).epochs_to_show).toBe(9)
    expect(onProblem).not.toHaveBeenCalled()
    vi.stubGlobal('accusleepyConfig', formatConfig({ ...DEFAULT_CONFIG, epochs_to_show: 1 }))
    expect(loadConfig(onProblem)).toEqual(DEFAULT_CONFIG)
    expect(onProblem.mock.calls[0][0]).toContain('at least 3')
  })

  it('use defaults if storage is disabled', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new Error('disabled')
      },
    })
    expect(loadConfig()).toEqual(DEFAULT_CONFIG)
  })
})
