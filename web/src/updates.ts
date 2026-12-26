// Tells the user about new versions of the desktop app. Python looks for them, in
// accusleepy/window/updates.py. The hosted app is always the latest version.
import { getElement, setText } from './dom'
import { runTask } from './local/backend'
import { call } from './local/server'
import { getStorage } from './storage'
import type { Workspace } from './workspace'

/** A newer version than the one that's installed */
export interface Update {
  version: string
  /** address of the release notes */
  releaseNotes: string
  /** how to install it by hand, and why the app can't do it, if that's the case */
  instructions: string
  /** null if we don't know which one is right */
  command: string | null
  /** whether it's safe for the app to install it */
  canInstall: boolean
}

/** What happened during the last update */
export interface UpdateResult {
  text: string
  /** how to fix it, or null if it worked */
  command: string | null
  /** location of pip's output, or null if it worked */
  log: string | null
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

function showBanner(update: Update): void {
  const { version, releaseNotes, instructions, command, canInstall } = update
  getElement('update-version').textContent = version
  getElement<HTMLAnchorElement>('update-notes').href = releaseNotes
  getElement('update-instructions').textContent = instructions
  const commandText = getElement('update-command')
  commandText.textContent = command
  commandText.hidden = command === null
  getElement<HTMLButtonElement>('install-update').disabled = !canInstall
  getElement('update').hidden = false
}

/** Say whether the last update worked. */
function showResult({ text, command, log }: UpdateResult): void {
  const banner = getElement('update-result')
  banner.querySelector('p')!.textContent = text
  const commandText = banner.querySelector<HTMLElement>('.command')!
  commandText.textContent = command
  commandText.hidden = command === null
  const details = banner.querySelector<HTMLElement>('.log')!
  details.querySelector('code')!.textContent = log
  details.hidden = log === null
  banner.hidden = false
}

/** Download the new version. Then, Python closes the window, installs it, and opens the app again. */
async function install(workspace: Workspace): Promise<void> {
  if (workspace.isBusy) {
    workspace.showError('Before updating, wait until this is finished, or cancel it.')
    return
  }
  let isReady = false
  await workspace.run(async (onProgress, signal) => {
    const text =
      'Downloading the update. When it’s ready, AccuSleePy will close to install it, and then open ' +
      'again. That can take a few minutes.'
    onProgress(text, null)
    const update = (fraction: number) => onProgress(text, fraction || null)
    await runTask('download-update', null, update, signal)
    isReady = true
  })
  // This asks about unsaved changes. The workspace has some until the download is finished.
  if (isReady) await call('install-update')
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

function connectDismiss(banner: HTMLElement, onDismiss: () => void = () => {}): void {
  const dismiss = banner.querySelector<HTMLElement>('.dismiss')!
  dismiss.addEventListener('click', () => {
    // otherwise, WebKit can keep the focus on the hidden button
    dismiss.blur()
    banner.hidden = true
    onDismiss()
  })
}

/**
 * Show a banner if there's a new version, unless the user dismissed it before. This also says
 * whether the last update worked.
 */
export function connectUpdates(workspace: Workspace): void {
  connectDismiss(getElement('update'), () =>
    storeDismissed(getElement('update-version').textContent),
  )
  connectDismiss(getElement('update-result'))
  getElement('install-update').addEventListener('click', () => {
    install(workspace).catch((error) => workspace.showError(error))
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

  // Python only has this the first time that the page loads after an update
  call<UpdateResult | null>('update-result')
    .then((result) => {
      if (result) showResult(result)
    })
    .catch((error) => console.warn("Couldn't find out if the last update worked:", error))

  // Python checks once, when the window opens. The page can be reloaded after that.
  call<Update | null>('update')
    .then((update) => {
      if (update && getStorage().getItem(DISMISSED_KEY) !== update.version) showBanner(update)
    })
    .catch((error) => console.warn("Couldn't find out if there's an update:", error))
}
