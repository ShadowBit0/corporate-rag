(() => {
  const script = document.currentScript
  if (!script?.src || document.querySelector('[data-corporate-rag]')) return
  const base = new URL('.', script.src)
  if (!['http:', 'https:'].includes(base.protocol)) return

  const mount = () => {
    if (document.querySelector('[data-corporate-rag]')) return
    const host = document.createElement('div')
    host.setAttribute('data-corporate-rag', '')
    host.hidden = true
    const shadow = host.attachShadow({ mode: 'open' })
    const css = document.createElement('link')
    css.rel = 'stylesheet'
    css.href = new URL('widget.css', base).href
    css.addEventListener('load', () => { host.hidden = false })
    const toggle = document.createElement('button')
    toggle.type = 'button'
    toggle.className = 'launch'
    toggle.textContent = 'Спросить по регламентам'
    toggle.setAttribute('aria-controls', 'rag-panel')
    toggle.setAttribute('aria-expanded', 'false')
    const panel = document.createElement('section')
    panel.id = 'rag-panel'
    panel.hidden = true
    panel.setAttribute('aria-label', 'Чат по регламентам')
    const close = document.createElement('button')
    close.type = 'button'
    close.className = 'close'
    close.textContent = 'Закрыть чат'
    const frame = document.createElement('iframe')
    frame.title = 'Чат по корпоративным регламентам'
    frame.referrerPolicy = 'no-referrer'
    frame.setAttribute('sandbox', 'allow-scripts allow-forms allow-same-origin allow-downloads allow-popups allow-popups-to-escape-sandbox')
    const show = (visible) => {
      if (visible && !frame.hasAttribute('src')) frame.src = new URL('widget', base).href
      panel.hidden = !visible
      toggle.hidden = visible
      toggle.setAttribute('aria-expanded', String(visible))
      const destination = visible ? close : toggle
      destination.focus()
    }
    toggle.addEventListener('click', () => show(true))
    close.addEventListener('click', () => show(false))
    shadow.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !panel.hidden) show(false)
    })
    panel.append(close, frame)
    shadow.append(css, toggle, panel)
    document.body.append(host)
  }
  if (document.body) mount()
  else document.addEventListener('DOMContentLoaded', mount, { once: true })
})()
