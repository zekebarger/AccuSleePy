// Settings shared with the desktop app. These will be editable in phase 2.
import defaults from '../../accusleepy/default_config.json'

export interface BrainState {
  name: string
  digit: number
}

export const UNDEFINED_LABEL = -1
export const BRAIN_STATES: readonly BrainState[] = defaults.brain_states
export const DEFAULT_EPOCH_LENGTH: number = defaults.default_epoch_length
export const EPOCHS_SHOWN: number = defaults.epochs_to_show

/** Everything the worker needs to know. This is passed to Python as JSON. */
export const WORKER_CONFIG = {
  brain_states: defaults.brain_states,
  emg_filter: defaults.emg_filter,
  epochs_to_show: defaults.epochs_to_show,
}
