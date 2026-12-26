// Replaces parts of the browser with the functions in app.py. This runs before the page loads.
{
  const ready = new Promise((resolve) => {
    if (window.pywebview?.api?.save) resolve(window.pywebview.api)
    else addEventListener('pywebviewready', () => resolve(window.pywebview.api), { once: true })
  })

  // storage: start with what Python has, and send it every change. Waiting for the response
  // means that nothing is lost if the window closes.
  localStorage.clear()
  for (const [key, value] of Object.entries(window.storedItems)) localStorage.setItem(key, value)
  const store = (key, value) => {
    const request = new XMLHttpRequest()
    request.open('POST', './storage', false)
    request.send(JSON.stringify({ key, value }))
    if (request.status !== 200) throw new Error("The settings couldn't be stored")
  }
  const { setItem, removeItem } = Storage.prototype
  Storage.prototype.setItem = function (key, value) {
    setItem.call(this, key, value)
    if (this === localStorage) store(key, String(value))
  }
  Storage.prototype.removeItem = function (key) {
    removeItem.call(this, key)
    if (this === localStorage) store(key, null)
  }

  // opening files: use our own dialog, so that Python knows where the files are
  async function chooseFiles(input) {
    const api = await ready
    const choices = await api.choose_files(input.accept, input.multiple)
    if (choices.length === 0) return
    const transfer = new DataTransfer()
    for (const { id, name, modified } of choices) {
      const response = await fetch(`./files/${id}`)
      if (!response.ok) throw new Error(`${name} couldn't be read`)
      transfer.items.add(new File([await response.blob()], name, { lastModified: modified }))
    }
    input.files = transfer.files
    input.dispatchEvent(new Event('input', { bubbles: true }))
    input.dispatchEvent(new Event('change', { bubbles: true }))
  }

  addEventListener(
    'click',
    (event) => {
      const input = event.target.closest?.('input[type="file"]')
      // whole folders aren't part of this prototype
      if (input && !input.webkitdirectory) {
        event.preventDefault()
        chooseFiles(input).catch(console.error)
        return
      }
      // otherwise, links to other sites would replace the page
      const link = event.target.closest?.('a[href^="https:"]')
      if (link) {
        event.preventDefault()
        ready.then((api) => api.open_link(link.href))
      }
    },
    true,
  )

  // saving labels: the app uses this in Chrome, so it'll do the same thing here
  window.showSaveFilePicker = async ({ suggestedName }) => {
    const api = await ready
    const choice = await api.choose_save_location(suggestedName)
    if (!choice) throw new DOMException('The user canceled', 'AbortError')
    return {
      name: choice.name,
      async createWritable() {
        const parts = []
        return {
          write: async (part) => void parts.push(part),
          close: () => api.save(choice.id, parts.join('')),
          abort: async () => {},
        }
      },
    }
  }
}
