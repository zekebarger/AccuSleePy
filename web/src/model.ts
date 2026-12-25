// Checks whether a classification model can score a recording
import type { BrainState } from './config'

/** Epoch lengths of the trained models in public/models, in seconds */
export const INCLUDED_EPOCH_LENGTHS = [2.5, 4, 5, 10]

/** Get the location of an included model, relative to the page. */
export const getIncludedModelPath = (epochLength: number) => `models/ssann_${epochLength}s.pth`

/** What a model file says about the model */
export interface ModelInfo {
  /** seconds */
  epochLength: number
  epochsPerImage: number
  /** "default" or "real-time" */
  type: string
  /** the brain states that existed when the model was trained */
  brainStates: BrainState[]
}

const getScoredNames = (states: BrainState[]) =>
  states.filter((state) => state.is_scored).map(({ name }) => name)

/**
 * Compare a model to the recording that's open, and the current settings.
 *
 * The model's output only says which scored brain state it chose by its position (first,
 * second, ...), so the settings need the same states in the same order.
 *
 * @returns a warning, or null if everything matches
 * @throws if the model can't be used
 */
export function checkModel(
  model: ModelInfo,
  epochLength: number,
  brainStates: BrainState[],
): string | null {
  if (model.type !== 'default') {
    throw new Error(
      'This model is for real-time scoring, which only uses earlier epochs. Choose a model with ' +
        'the “default” type.',
    )
  }
  if (model.epochLength !== epochLength) {
    throw new Error(
      `This model needs an epoch length of ${model.epochLength} seconds, but this recording was ` +
        `opened with ${epochLength} seconds.`,
    )
  }
  const expected = getScoredNames(model.brainStates)
  const actual = getScoredNames(brainStates)
  const comparison =
    `The model’s are ${expected.join(', ')}. The ones that are scored in your settings are ` +
    `${actual.join(', ')}.`
  if (expected.length !== actual.length) {
    throw new Error(`This model has a different number of brain states. ${comparison}`)
  }
  const isSame = expected.every((name, i) => name.toLowerCase() === actual[i].toLowerCase())
  return isSame ? null : `This model’s brain states might not match yours. ${comparison}`
}
