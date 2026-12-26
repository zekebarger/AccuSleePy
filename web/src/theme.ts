import { setPalette } from './plots/colors'
import { getStorage } from './storage'

/** Key in local storage. index.html also uses this, to set the theme before the page appears. */
const STORAGE_KEY = 'accusleepy.theme'

const root = document.documentElement
const listeners: (() => void)[] = []

/** Check which theme is in use. style.css uses the same attribute. */
function isDark(): boolean {
  return root.dataset.theme === 'dark'
}

function toggleTheme(): void {
  const theme = isDark() ? 'light' : 'dark'
  root.dataset.theme = theme
  try {
    getStorage().setItem(STORAGE_KEY, theme)
  } catch (error) {
    console.warn("Couldn't remember the theme:", error)
  }
  update()
}

function update(): void {
  for (const button of document.querySelectorAll('.theme')) {
    button.setAttribute('aria-checked', String(isDark()))
  }
  // CSS can't change the colors in the plots
  setPalette(isDark())
  for (const listener of listeners) listener()
}

/** Do something after the colors change. */
export function onThemeChange(listener: () => void): void {
  listeners.push(listener)
}

export function connectTheme(): void {
  for (const button of document.querySelectorAll('.theme')) {
    button.addEventListener('click', toggleTheme)
  }
  update()
}
