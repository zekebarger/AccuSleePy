import { setPalette } from './plots/colors'

/** Key in local storage. index.html also uses this, to set the theme before the page appears. */
const STORAGE_KEY = 'accusleepy.theme'

type Theme = 'system' | 'light' | 'dark'

const systemIsDark = matchMedia('(prefers-color-scheme: dark)')
const listeners: (() => void)[] = []

/** The theme the user chose. style.css uses the same attribute. */
function getTheme(): Theme {
  const { theme } = document.documentElement.dataset
  return theme === 'light' || theme === 'dark' ? theme : 'system'
}

function setTheme(theme: Theme): void {
  if (theme === 'system') delete document.documentElement.dataset.theme
  else document.documentElement.dataset.theme = theme
  try {
    if (theme === 'system') localStorage.removeItem(STORAGE_KEY)
    else localStorage.setItem(STORAGE_KEY, theme)
  } catch (error) {
    console.warn("Couldn't remember the theme:", error)
  }
  update()
}

function update(): void {
  const theme = getTheme()
  for (const button of document.querySelectorAll<HTMLElement>('[data-set-theme]')) {
    button.setAttribute('aria-pressed', String(button.dataset.setTheme === theme))
  }
  // CSS can't change the colors in the plots
  setPalette(theme === 'system' ? systemIsDark.matches : theme === 'dark')
  for (const listener of listeners) listener()
}

/** Do something after the colors change, either here or in the system's settings. */
export function onThemeChange(listener: () => void): void {
  listeners.push(listener)
}

export function connectTheme(): void {
  for (const button of document.querySelectorAll<HTMLElement>('[data-set-theme]')) {
    button.addEventListener('click', () => setTheme(button.dataset.setTheme as Theme))
  }
  systemIsDark.addEventListener('change', update)
  update()
}
