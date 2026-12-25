import { describe, expect, it } from 'vitest'
import { DEFAULT_CONFIG } from '../../src/config'
import { checkModel, type ModelInfo } from '../../src/model'

const states = DEFAULT_CONFIG.brain_states
const [rem, wake, nrem] = states
const model: ModelInfo = {
  epochLength: 2.5,
  epochsPerImage: 9,
  type: 'default',
  brainStates: states,
}
const artifact = { name: 'Artifact', digit: 4, is_scored: false, frequency: 0 }

describe('checking a model', () => {
  it('accepts one that matches', () => {
    expect(checkModel(model, 2.5, states)).toBeNull()
  })

  it('ignores states that are not scored, digits, and capitalization', () => {
    const changed = [{ ...rem, digit: 7, name: 'rem' }, artifact, wake, nrem]
    expect(checkModel(model, 2.5, changed)).toBeNull()
  })

  it('warns about different names or a different order', () => {
    const warning = checkModel(model, 2.5, [wake, rem, nrem])
    expect(warning).toContain('model’s are REM, Wake, NREM')
    expect(warning).toContain('your settings are Wake, REM, NREM')
    expect(checkModel(model, 2.5, [{ ...rem, name: 'Artifact' }, wake, nrem])).not.toBeNull()
  })

  it('rejects models that cannot be used', () => {
    const check = (changes: Partial<ModelInfo>) => () =>
      checkModel({ ...model, ...changes }, 2.5, states)
    expect(check({ type: 'real-time' })).toThrow('real-time')
    expect(check({ epochLength: 4 })).toThrow('4 seconds')
    expect(check({ brainStates: [rem, wake] })).toThrow('different number')
  })
})
