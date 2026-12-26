// Tells the user about new versions of the desktop app. Python looks for them, in
// accusleepy/window/updates.py. The hosted app is always the latest version.
import { getElement, setText } from './dom'
import { call } from './local/server'
import { getStorage } from './storage'

/** A newer version than the one that's installed */
export interface Update {
  version: string
  /** address of the release notes */
  releaseNotes: string
  /** how to install it */
  instructions: string
  /** null if we don't know which one is right */
  command: string | null
}

/** The version that the user already dismissed */
const DISMISSED_KEY = 'accusleepy.update-dismissed'

/** Remember which version was dismissed, or forget it if this is null. */
function storeDismissed(version: string | null): void {
  try {
    if (version === null) getStorage().removeItem(DISMISSED_KEY)
    else getStorage().setItem(DISMISSED_KEY, version)
  } catch (error) {
    console.warn("Couldn't remember which update was dismissed:", error)
  }
}

function showBanner({ version, releaseNotes, instructions, command }: Update): void {
  getElement('update-version').textContent = version
  getElement<HTMLAnchorElement>('update-notes').href = releaseNotes
  getElement('update-instructions').textContent = instructions
  const commandText = getElement('update-command')
  commandText.textContent = command
  commandText.hidden = command === null
  getElement('update').hidden = false
}

/** Check for updates now, and explain the result in the settings. */
async function checkNow(status: HTMLElement): Promise<void> {
  setText(status, 'Checking…')
  try {
    const update = await call<Update | null>('check-for-updates')
    if (!update) {
      getElement('update').hidden = true
      setText(status, 'You have the latest version.')
      return
    }
    // the user wants to know about it now, even if they dismissed it before
    storeDismissed(null)
    showBanner(update)
    setText(
      status,
      `Version ${update.version} is available. Close the settings to see how to install it.`,
    )
  } catch (error) {
    setText(status, error instanceof Error ? error.message : String(error))
  }
}

/** Show a banner if there's a new version, unless the user dismissed it before. */
export function connectUpdates(): void {
  const banner = getElement('update')
  const dismiss = banner.querySelector<HTMLElement>('.dismiss')!
  dismiss.addEventListener('click', () => {
    // otherwise, WebKit can keep the focus on the hidden button
    dismiss.blur()
    banner.hidden = true
    storeDismissed(getElement('update-version').textContent)
  })

  const button = getElement<HTMLButtonElement>('check-now')
  const status = getElement('update-status')
  button.addEventListener('click', () => {
    if (button.ariaDisabled === 'true') return
    // disabling it would lose the focus
    button.ariaDisabled = 'true'
    void checkNow(status).finally(() => {
      button.ariaDisabled = null
    })
  })

  // Python checks once, when the window opens. The page can be reloaded after that.
  call<Update | null>('update')
    .then((update) => {
      if (update && getStorage().getItem(DISMISSED_KEY) !== update.version) showBanner(update)
    })
    .catch((error) => console.warn("Couldn't find out if there's an update:", error))
}
