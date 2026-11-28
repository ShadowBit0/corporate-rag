const get = (selector) => document.querySelector(selector)
const widget = location.pathname === '/widget'
const state = {
  view: 'chat', session: '', sessions: [], tickets: [], busy: false,
  history: { messages: [], pending: null }, revision: 0,
}

function browserId() {
  const key = 'corporate-rag-browser'
  let identifier
  try { identifier = localStorage.getItem(key) } catch { /* Partitioned storage can be unavailable. */ }
  if (/^[a-f0-9]{64}$/.test(identifier || '')) return identifier
  identifier = Array.from(crypto.getRandomValues(new Uint8Array(32)),
    (value) => value.toString(16).padStart(2, '0')).join('')
  try { localStorage.setItem(key, identifier) } catch { /* Use the ID held by this page. */ }
  return identifier
}

const identifier = browserId()
const labels = {
  CHAT: 'Поиск по регламентам', documents: 'Документы', tickets: 'Обращения', faq: 'Разъяснения',
  queued: 'В очереди', running: 'Индексация', indexed: 'В базе', failed: 'Ошибка',
  accepted: 'Принято SMTP', accepted_partial: 'Принято для части получателей',
  sending: 'Отправляется', retry: 'Ожидает повтора', uncertain: 'Результат отправки неизвестен',
  unconfigured: 'Почта не настроена', indexing: 'Разъяснение индексируется',
  resolved: 'Разъяснение доступно', review_required: 'Разъяснение на повторной проверке',
  index_failed: 'Ошибка индексации разъяснения', superseded: 'Заменена',
}

const errors = {
  CONVERSATION_OR_INDEX_CHANGED: 'Диалог или индекс обновился. Отправьте сообщение ещё раз.',
  INVALID_CLARIFICATION: 'Выберите допустимое уточнение.',
  INVALID_ARCHIVE_FORMAT: 'Выберите SQLite-архив, экспортированный из раздела «Документы».',
  INVALID_ARCHIVE_DOCUMENT: 'В архиве обнаружен некорректный документ.',
  INVALID_ARCHIVE_CHECKSUM: 'Один из оригиналов в архиве повреждён.',
  ARCHIVE_TOO_LARGE: 'Архив превышает допустимый размер.',
  ARCHIVE_TOO_MANY_DOCUMENTS: 'Архив поддерживает до 5000 регламентов.',
  ARCHIVE_ORIGINAL_SIZE_LIMIT: 'Размер одного из оригиналов выходит за пределы лимита загрузки.',
  ARCHIVE_ORIGINAL_UNAVAILABLE: 'Один из оригиналов недоступен для выгрузки.',
  INVALID_DOCUMENT: 'Проверьте файл и реквизиты документа.',
  DOCUMENT_NOT_FOUND: 'Документ уже отсутствует в базе.',
  UNSUPPORTED_FILE: 'Этот формат файла не поддерживается.',
  DATABASE_UNAVAILABLE: 'База временно недоступна.',
  REQUEST_TOO_LARGE: 'Запрос превышает допустимый размер.',
  FILE_TOO_LARGE: 'Файл превышает допустимый размер.',
  TOO_MANY_FILES: 'Выберите до 20 файлов за раз.',
  INVALID_FILE_DATES: 'Не удалось прочитать даты файлов.',
  INVALID_OFFICE_FILE: 'Файл Office повреждён или недоступен для чтения.',
  INVALID_DOCX: 'Файл DOCX повреждён или недоступен для чтения.',
  OCR_NOT_CONFIGURED: 'Для распознавания сканов включите OCR.',
}

async function api(path, options = {}) {
  const headers = { 'X-RAG-Request': '1', 'X-RAG-Client': identifier }
  if (typeof options.body === 'string') headers['Content-Type'] = 'application/json'
  const response = await fetch('/api' + path, { ...options, headers, credentials: 'omit' })
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    const error = new Error(errors[payload.detail] || 'Запрос не удалось выполнить. Попробуйте ещё раз.')
    error.status = response.status
    throw error
  }
  return response.status === 204 ? undefined : response.json()
}

function element(tag, text = '', className = '') {
  const node = document.createElement(tag)
  node.textContent = text
  node.className = className
  return node
}

function button(text, action, className = '') {
  const node = element('button', text, className)
  node.type = 'button'
  node.addEventListener('click', () => Promise.resolve(action()).catch(showError))
  return node
}

function link(text, url, newTab = false) {
  const node = element('a', text)
  node.href = url
  if (newTab) { node.target = '_blank'; node.rel = 'noreferrer' }
  return node
}

function showError(error) {
  const box = get('#error')
  box.hidden = !error
  box.textContent = error?.message || ''
}

function renderDetails(source) {
  const dialog = get('#details')
  dialog.querySelector('h2').textContent = source.title
  const metadata = [source.department, source.section, source.clause && 'Пункт ' + source.clause,
    source.page && 'Страница ' + source.page, source.version].filter(Boolean)
  dialog.querySelector('p').textContent = metadata.join(' · ')
  dialog.querySelector('blockquote').textContent = source.text || ''
  const actions = dialog.querySelector('.actions')
  actions.replaceChildren()
  if (source.document_url) {
    const url = source.document_url + (source.page ? '#page=' + source.page : '')
    actions.append(link('Открыть оригинал ↗', url, true))
  }
  if (source.origin_url) actions.append(link('Исходная ссылка ↗', source.origin_url, true))
  if (!dialog.open) dialog.showModal()
}

async function openFaq(id) {
  const entry = await api('/knowledge/faq/' + id)
  renderDetails({ title: entry.question, text: entry.answer, department: entry.context.departments?.join(', ') })
}

function renderSessions() {
  if (widget) return
  get('#sessions').replaceChildren(...state.sessions.map((session) => {
    const node = button(session.title || 'Новый диалог', () => openSession(session.id))
    if (session.id === state.session) node.setAttribute('aria-current', 'true')
    node.disabled = state.busy
    return node
  }))
}

function renderChat(scroll = false) {
  const transcript = get('#transcript')
  transcript.replaceChildren()
  const history = state.history.messages
  if (!history.length && !state.busy) transcript.append(get('#empty-chat').content.cloneNode(true))
  const lastQuestion = [...history].reverse().find((item) => item.clarification)
  for (const item of history) {
    if (item.role === 'user') {
      transcript.append(element('article', item.text, 'message user-message'))
      continue
    }
    const message = element('article', '', 'message assistant-message')
    message.append(item.clarification
      ? element('strong', item.clarification.question)
      : element('p', item.text, 'answer-text'))
    for (const notice of item.notices || []) message.append(element('p', notice, 'notice'))
    const groups = new Map()
    for (const [index, source] of (item.sources || []).entries()) {
      const scope = source.department || ''
      if (!groups.has(scope)) groups.set(scope, [])
      groups.get(scope).push({ source, number: index + 1 })
    }
    for (const [scope, sources] of groups) {
      const group = element('section', '', 'source-group')
      if (item.action === 'MULTI_CONTEXT') group.append(element('h3', scope || 'Общие положения'))
      for (const { source, number } of sources) {
        const citation = element('div', '', 'citation')
        if (source.text && !item.summarized) citation.append(element('blockquote', source.text))
        const label = [item.summarized ? '[' + number + '] ' + source.title : source.title,
          source.clause && 'п. ' + source.clause,
          source.page && 'стр. ' + source.page, source.kind === 'expert' && 'экспертное разъяснение']
          .filter(Boolean).join(' · ')
        citation.append(source.inactive ? element('small', label + ' · источник обновлён') :
          button(label + ' ↗', async () => renderDetails(await api('/sources/' + source.id)), 'text-button'))
        group.append(citation)
      }
      message.append(group)
    }
    if (lastQuestion?.id === item.id && state.history.pending && !state.busy) {
      const actions = element('div', '', 'actions')
      for (const option of item.clarification.options) actions.append(button(option, () => send(option)))
      message.append(actions)
    }
    if (item.ticket_id) {
      const row = element('div', 'Обращение ' + item.ticket_id.slice(0, 8), 'ticket-inline')
      const ticket = state.tickets.find(({ id }) => id === item.ticket_id)
      row.append(element('span', ticket ? labels[ticket.status === 'queued' ? ticket.mail_status : ticket.status] : 'Проверяем статус'))
      if (ticket?.faq_id) row.append(button('Открыть разъяснение ↗', () => openFaq(ticket.faq_id), 'text-button'))
      message.append(row)
    }
    transcript.append(message)
  }
  if (state.busy) transcript.append(element('p', 'Ищем и проверяем источники…', 'processing'))
  get('#composer label').textContent = state.history.pending ? 'Ответ на уточнение' : 'Ваш вопрос'
  for (const control of get('#composer').elements) control.disabled = state.busy
  get('#new-chat').disabled = state.busy
  get('#widget-new').disabled = state.busy
  if (scroll) transcript.scrollTop = transcript.scrollHeight
}

const sessionKey = widget ? 'corporate-rag-widget-session' : 'corporate-rag-web-session'

function selectSession(id) {
  state.session = id
  try { sessionStorage.setItem(sessionKey, id) } catch { /* Keep the session in this page. */ }
}

async function openSession(id) {
  const revision = ++state.revision
  const history = await api('/chat/sessions/' + id + '/messages')
  if (revision !== state.revision) return
  selectSession(id)
  state.history = history
  get('#question').value = ''
  await switchView('chat')
  renderSessions()
}

async function refreshSessions() {
  if (!widget) { state.sessions = await api('/chat/sessions'); renderSessions() }
}

async function startSession() {
  const session = await api('/chat/sessions', { method: 'POST' })
  selectSession(session.id)
  state.history = { messages: [], pending: null }
  state.revision += 1
  await refreshSessions()
  return session.id
}

async function send(text) {
  const value = text.trim()
  if (!value || state.busy) return
  state.busy = true
  showError()
  renderChat(true)
  renderSessions()
  try {
    const id = state.session || await startSession()
    const url = '/chat/sessions/' + id + '/messages'
    await api(url, { method: 'POST', body: JSON.stringify({ text: value, mode: 'auto' }) })
    const [history, tickets] = await Promise.all([api(url), api('/tickets')])
    state.history = history
    state.tickets = tickets
    get('#question').value = ''
    await refreshSessions()
  } finally {
    state.busy = false
    renderChat(true)
    renderSessions()
  }
}

async function refreshDocuments() {
  const [documents, jobs] = await Promise.all([api('/documents'), api('/indexing/jobs')])
  if (state.view !== 'documents') return
  const select = get('#document-metadata select')
  const selected = select.value
  select.replaceChildren(new Option('Новый документ', ''), ...documents.map((doc) => new Option(doc.title, doc.id)))
  select.value = documents.some(({ id }) => id === selected) ? selected : ''
  get('#document-list').replaceChildren(...documents.map((doc) => {
    const item = element('article', '', 'list-item')
    const info = element('div')
    const metadata = [doc.department || 'Для всех дирекций', doc.version && 'Версия ' + doc.version]
    info.append(element('h2', doc.title), element('p', metadata.filter(Boolean).join(' · ')))
    const problem = jobs.find((job) => job.document_id === doc.id)?.error
    if (problem) info.append(element('p', errors[problem] || problem, 'notice'))
    const actions = element('div', '', 'actions')
    actions.append(element('span', labels[doc.status] || doc.status, 'status'))
    if (doc.active_version_id) actions.append(link('Оригинал ↗', '/api/documents/' + doc.id + '/original', true))
    const index = button('Переиндексировать', async () => {
      await api('/documents/' + doc.id + '/index', { method: 'POST' })
      await refreshDocuments()
    })
    index.disabled = ['queued', 'running'].includes(doc.status)
    const remove = button('Удалить', async () => {
      if (!window.confirm('Удалить «' + doc.title + '» из базы?')) return
      remove.disabled = true
      try {
        await api('/documents/' + doc.id, { method: 'DELETE' })
        await refreshDocuments()
      } finally { remove.disabled = false }
    }, 'danger')
    remove.setAttribute('aria-label', 'Удалить ' + doc.title)
    actions.append(index, remove)
    item.append(info, actions)
    return item
  }))
}

function renderTickets() {
  const items = state.tickets.map((ticket) => {
    const item = element('article', '', 'list-item')
    const info = element('div')
    info.append(element('h2', 'Обращение ' + ticket.id.slice(0, 8)),
      element('p', [labels[ticket.mail_status], ticket.status !== 'queued' && labels[ticket.status]].filter(Boolean).join(' · ')))
    item.append(info)
    if (ticket.faq_id) item.append(button('Открыть разъяснение', () => openFaq(ticket.faq_id)))
    return item
  })
  get('#tickets').replaceChildren(...(items.length ? items : [element('p', 'Обращений пока нет.', 'muted')]))
}

async function refreshFaq() {
  const entries = await api('/knowledge/faq')
  if (state.view !== 'faq') return
  get('#faq').replaceChildren(...(entries.length ? entries.map((entry) => {
    const item = element('article', '', 'list-item')
    item.append(element('h2', entry.question), button('Открыть', () => openFaq(entry.id)))
    return item
  }) : [element('p', 'Опубликованных разъяснений пока нет.', 'muted')]))
}

async function switchView(view) {
  if (widget && view !== 'chat') return
  state.view = view
  showError()
  get('main').classList.toggle('chat-view', view === 'chat')
  get('.top h1').textContent = view === 'chat' ? labels.CHAT : labels[view]
  get('#transcript').hidden = get('#composer').hidden = view !== 'chat'
  get('#sessions').hidden = get('#new-chat').hidden = view !== 'chat'
  for (const section of ['documents', 'tickets', 'faq']) get('#' + section).hidden = view !== section
  for (const trigger of document.querySelectorAll('[data-view]')) {
    if (trigger.dataset.view === view) trigger.setAttribute('aria-current', 'page')
    else trigger.removeAttribute('aria-current')
  }
  if (view === 'chat') renderChat(true)
  if (view === 'documents') await refreshDocuments()
  if (view === 'tickets') { state.tickets = await api('/tickets'); renderTickets() }
  if (view === 'faq') await refreshFaq()
}

function enableForm(selector, endpoint, statusSelector, success, prepare) {
  get(selector).addEventListener('submit', async (event) => {
    event.preventDefault()
    const form = event.currentTarget
    const submit = form.querySelector('button')
    const status = get(statusSelector)
    submit.disabled = true
    status.textContent = 'Загрузка…'
    showError()
    try {
      const data = new FormData(form)
      if (prepare) prepare(data, form)
      const result = await api(endpoint, { method: 'POST', body: data })
      form.reset()
      status.textContent = success(result)
      await refreshDocuments()
    } catch (error) {
      status.textContent = ''
      showError(error)
    } finally { submit.disabled = false }
  })
}

function modifiedDate(file) {
  return file.lastModified > 0 ? new Date(file.lastModified).toISOString().slice(0, 10) : ''
}

async function uploadFiles(files, status) {
  const policy = await api('/documents/upload-policy')
  const outcomes = []
  let group = []
  let bytes = 0
  async function submitGroup() {
    if (!group.length) return
    const body = new FormData()
    for (const file of group) {
      body.append('files', file)
      body.append('modified', modifiedDate(file))
    }
    const result = await api('/documents/batch', { method: 'POST', body })
    outcomes.push(...result.files)
    status.textContent = 'Обработано файлов: ' + outcomes.length + ' из ' + files.length + '.'
    group = []
    bytes = 0
  }
  for (const file of files) {
    if (file.size > policy.file_bytes) {
      outcomes.push({ filename: file.name, error: 'FILE_TOO_LARGE' })
      continue
    }
    if (group.length >= policy.files_per_request || bytes + file.size > policy.batch_bytes) {
      await submitGroup()
    }
    group.push(file)
    bytes += file.size
  }
  await submitGroup()
  return outcomes
}

async function uploadSelection(files) {
  const status = get('#upload-status')
  const failures = get('#upload-errors')
  failures.replaceChildren()
  failures.hidden = true
  status.textContent = 'Загрузка…'
  showError()
  try {
    const result = await uploadFiles(files, status)
    const rejected = result.filter(({ error }) => error)
    status.textContent = 'Принято файлов: ' + (result.length - rejected.length) +
      (rejected.length ? '. Ошибки: ' + rejected.length + '.' : '.')
    failures.replaceChildren(...rejected.map(({ filename, error }) =>
      element('li', filename + ' — ' + (errors[error] || errors.INVALID_DOCUMENT))))
    failures.hidden = !rejected.length
    await refreshDocuments()
  } catch (error) {
    status.textContent = ''
    showError(error)
  }
}

let uploads = Promise.resolve()
function queueUpload(files) {
  if (files.length) uploads = uploads.then(() => uploadSelection(files))
}

const fileInput = get('#upload-files')
const dropzone = get('#dropzone')
dropzone.addEventListener('click', () => fileInput.click())
fileInput.addEventListener('change', () => {
  queueUpload([...fileInput.files])
  fileInput.value = ''
})
const isFileDrag = (event) => event.dataTransfer && Array.from(event.dataTransfer.types).includes('Files')
dropzone.addEventListener('dragover', (event) => {
  if (!isFileDrag(event)) return
  event.preventDefault()
  event.dataTransfer.dropEffect = 'copy'
  dropzone.classList.add('is-dragging')
})
dropzone.addEventListener('dragleave', (event) => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove('is-dragging')
})
dropzone.addEventListener('drop', (event) => {
  dropzone.classList.remove('is-dragging')
  if (!isFileDrag(event)) return
  event.preventDefault()
  queueUpload([...event.dataTransfer.files])
})
for (const type of ['dragover', 'drop']) document.addEventListener(type, (event) => {
  if (state.view === 'documents' && isFileDrag(event) && !event.target.closest?.('input[type=file]')) {
    event.preventDefault()
  }
})

async function restoreChat() {
  let previous
  try { previous = sessionStorage.getItem(sessionKey) } catch { /* Storage is optional. */ }
  if (!previous) return
  state.busy = true
  renderChat()
  try {
    await openSession(previous)
    state.tickets = await api('/tickets')
  } catch (error) {
    if (error.status !== 404) showError(error)
    else selectSession('')
  } finally {
    state.busy = false
    renderChat(true)
    renderSessions()
  }
}

if (widget) {
  get('.workspace').classList.add('embedded')
  get('.sidebar').hidden = true
  get('.widget-actions').hidden = false
}
for (const trigger of document.querySelectorAll('[data-view]')) {
  trigger.addEventListener('click', () => { if (!state.busy) switchView(trigger.dataset.view).catch(showError) })
}
for (const target of ['#new-chat', '#widget-new']) get(target).addEventListener('click', async () => {
  if (state.busy) return
  try { await startSession(); await switchView('chat'); get('#question').focus() }
  catch (error) { showError(error) }
})
get('#details button').addEventListener('click', () => get('#details').close())
get('#composer').addEventListener('submit', (event) => {
  event.preventDefault()
  send(get('#question').value).catch(showError)
})
enableForm('#manual-upload', '/documents/upload', '#manual-upload-status', () => 'Документ принят.',
  (data, form) => {
    const file = data.get('file')
    const destination = form.querySelector('select').selectedOptions[0]
    const name = file.name.replace(/\.[^.]+$/, '').trim() || file.name
    data.set('title', data.get('title').trim() || (destination?.value ? destination.textContent : name))
    if (!data.get('document_id')) data.delete('document_id')
    data.set('modified', modifiedDate(file))
  })
enableForm('#archive', '/corpus/archive', '#archive-status', (result) =>
  'В очереди: ' + result.queued + '. Уже есть в базе: ' + result.skipped + '.' +
  (result.conflicts ? ' Отличающиеся редакции: ' + result.conflicts + '.' : ''))
renderChat()
restoreChat().then(refreshSessions).catch(showError)
window.setInterval(async () => {
  try {
    if (state.view === 'documents') await refreshDocuments()
    if (state.view === 'tickets' || (state.view === 'chat' && state.tickets.length)) {
      const tickets = await api('/tickets')
      if (JSON.stringify(tickets) !== JSON.stringify(state.tickets)) {
        state.tickets = tickets
        if (state.view === 'tickets') renderTickets()
        else renderChat()
      }
    }
  } catch (error) { showError(error) }
}, 4500)
