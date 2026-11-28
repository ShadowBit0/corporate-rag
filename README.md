# Корпоративные регламенты

FastAPI обслуживает локальный поиск по корпоративным регламентам, чат со ссылками на положения, экспертные обращения и перенос базы. WebUI и виджет состоят из HTML, CSS и JavaScript и поставляются готовыми к запуску.

## Windows x64

Откройте [start.cmd](start.cmd) двойным щелчком. При первом запуске он подготавливает uv, Python 3.12, зависимости и модели для выбранного режима и открывает WebUI. При отсутствии uv скачивается официальный Windows-пакет в `.tools`. Скрипт запускает его по полному пути, системный и пользовательский PATH не меняются. Последующие запуски используют локальные файлы. Остановка выполняется через Ctrl+C.

~~~bat
start.cmd -Cpu
start.cmd -PrepareOnly
start.cmd -NoBrowser
~~~

Обычный запуск автоматически проверяет NVIDIA. При доступной CUDA llama.cpp выбирает число слоёв по объёму видеопамяти. Для Qwen запускается draft-mtp с отдельным GGUF. При сбое MTP скрипт пробует обычную CUDA, при её недоступности — CPU. На Windows официальный бинарник llama.cpp b12758 собран с CUDA 12.4 и загружает CUDA Runtime и cuBLAS из набора CUDA 12.9.1. На CPU продолжают работать E5 и OCR. [Сборки llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12758) · [Библиотеки NVIDIA](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json) · [MTP в llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)

WebUI по умолчанию доступен на 127.0.0.1:8000. Для доступа из доверенной локальной сети установите RAG_BIND_HOST=0.0.0.0 и ограничьте входящие подключения правилами сети. Все посетители этого адреса могут читать и загружать регламенты, импортировать и экспортировать корпус. Идентификатор браузера используется для выбора своих диалогов и обращений. История, созданная ранее через аккаунты, сохраняется в SQLite, но к новым браузерным диалогам автоматически не подключается.

## Режимы генерации

| RAG_LLM_PROVIDER | Поведение |
|---|---|
| local | Локальный llama.cpp. Windows CMD подготавливает Qwen и запускает процесс. В Docker сервис включается профилем local-llm |
| api | Асинхронные запросы к настроенному OpenAI-совместимому Chat Completions API |
| disabled | WebUI и операции с регламентами доступны, генерация выключена |

Скопируйте .env.example в .env и задайте параметры нужного режима. Пример для API в разрешённом контуре:

~~~dotenv
RAG_LLM_PROVIDER=api
RAG_LLM_URL=https://llm.lan.example/v1
RAG_LLM_MODEL=имя-модели-провайдера
RAG_LLM_API_KEY=значение-ключа
~~~

Ключ используется только на сервере. Для внешнего HTTPS endpoint режим api передаёт провайдеру вопрос и найденные выдержки. Настраивайте его только для провайдера, которому разрешено обрабатывать этот корпус. Для разрешённого HTTP API в закрытой сети можно явно задать RAG_LLM_ALLOW_INSECURE_HTTP=true. Настройки RAG_LLM_API_FORMAT, RAG_LLM_API_TOKEN_FIELD и RAG_LLM_API_SEND_TEMPERATURE помогают совместить формат запроса с провайдером. Платформы с собственным несовместимым протоколом требуют адаптера.

## Docker Compose

Подготовьте E5 локально перед первым запуском. GPU-образ и GGUF для обычного запуска в режиме api или disabled не требуются.

~~~bash
uv sync --locked --python 3.12 --no-install-project
uv run --no-sync python -m app.prepare_models e5
docker compose up -d --build
~~~

Compose по умолчанию запускает app и worker. Чтобы подключить локальную генерацию и дать скрипту выбрать CUDA или CPU, подготовьте Qwen и запустите обёртку. В .env оставьте RAG_LLM_URL незаданным или укажите http://llm:8080.

~~~bash
uv run --no-sync python -m app.prepare_models qwen
uv run --no-sync python -m app.launcher compose
~~~

Укажите RAG_LLM_PROVIDER=local в .env для локальной генерации. Обёртка включает профиль local-llm и проверяет пробную генерацию. Прямая команда с CPU-профилем — docker compose --profile local-llm up -d при том же значении RAG_LLM_PROVIDER. При переходе из local в api или disabled обёртка останавливает контейнер llama.cpp. Профиль GPU использует готовый официальный образ llama.cpp `server-cuda12-b12808` с CUDA 12.8.1 и зафиксированным digest. На Docker Desktop для Windows нужен WSL 2 с доступом к GPU. [Готовые образы llama.cpp](https://github.com/ggml-org/llama.cpp/pkgs/container/llama.cpp) · [GPU в Docker Desktop](https://docs.docker.com/desktop/features/gpu/)

Для сканов проверьте лицензию OCRia и явно подготовьте пакет на платформе worker. В нативном запуске RAG_OCR_ENABLED=true включает подготовку. Для Linux разделяйте каталог пакета и ONNX Runtime от нативной Windows установки.

~~~bash
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)/models:/models" \
  -e RAG_MODEL_DIR=/models -e LITEPARSE_MODEL_DIR=/models/liteparse-linux \
  corporate-rag:local python -m app.prepare_models ocr
~~~

Установите RAG_OCR_ENABLED=true для использования OCR. На Windows замените $(pwd)/models абсолютным путём к models и используйте UID 0 в подготовительном контейнере. [Лицензия OCRia](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE)

## Документы и ответы

В разделе «Документы» загрузите PDF, DOCX, UTF-8 TXT, Markdown, HTML, PNG или JPEG. Укажите официальные метаданные, когда они известны. Для новой редакции выберите существующий документ. Старая редакция доступна до успешной публикации новой. Ответ содержит выдержки из действующих источников. OCR-текст помечается, а сложные таблицы и схемы можно сверить с оригиналом.

Кнопка «Экспортировать SQLite» выгружает действующие регламенты, метаданные и оригиналы в regulations.sqlite3. Импорт проверяет схему, размеры и контрольные суммы, затем ставит новые документы в очередь индексации. Повторные записи пропускаются. Отличающиеся редакции того же источника учитываются отдельно. Лимит архива составляет 5000 регламентов и 256 МиБ по умолчанию. Лимит размера задаётся через RAG_ARCHIVE_LIMIT.

## Виджет для сайта

В RAG_WIDGET_ORIGINS задайте точные адреса порталов, например ["http://portal.lan","https://portal.example.com"]. Используйте протокол, совместимый со страницей портала. Для HTTPS-портала разместите RAG за HTTPS-прокси.

~~~html
<script src="http://rag.lan:8000/widget.js" defer></script>
~~~

Виджет открывает адаптивную панель с чатом в iframe. При собственной CSP портала разрешите origin RAG в script-src, style-src и frame-src. Полный WebUI доступен по тому же адресу.

## Экспертная почта

Задайте разрешённый ящик качества, параметры TLS SMTP и IMAP, RAG_LAN_EMPLOYEE_EMAIL для общего адреса в CC, RAG_MAIL_AUTHSERV_ID и RAG_EXPERT_ADDRESSES. Доверенный шлюз удаляет входящие копии своего Authentication-Results и добавляет заголовок, удостоверяющий конкретную учётную запись эксперта.

~~~text
Authentication-Results: edge.example.test; auth=pass smtp.auth=expert@example.test
~~~

Эксперт сохраняет In-Reply-To или References и начинает финальное письмо со следующего блока.

~~~text
Финальный ответ:
Вопрос FAQ: <обобщённый вопрос>
<разъяснение с условиями применимости>
~~~

Публичная формулировка должна быть без персональных данных и идентификаторов отдельных проектов. Письмо хранится локально для аудита. Изменение связанного регламента переводит FAQ на повторную проверку. Статус «Принято SMTP» показывает подтверждение сервером отправки. Для корпоративной приёмки нужен согласованный почтовый контур.

## API и проверки

OpenAPI доступен по /api/openapi.json. Запросы, меняющие данные, передают X-RAG-Request: 1, а API диалогов и обращений получает случайный 64-значный hex-идентификатор в X-RAG-Client. /health проверяет процесс. /ready показывает состояние индекса и режим генерации. Доступность внешней модели проверяется первым запросом к ней.

~~~bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
docker compose --env-file .env.example config --quiet
~~~

### Вопросы по четырём примерам регламентов

Для проверки корпоративного корпуса нужны четыре локальных DOCX в `docs/` и локальный набор `tests/regulation_cases.json` с вопросами и эталонными цитатами. Установите RAG_TEST_REGULATIONS=1 и запустите pytest -m regulations. С RAG_TEST_LIVE=1 дополнительно проверяются реальный поиск и ответы агента. Для pytest -m live нужны локальные модели и OpenSSL для тестового TLS-контура. Проверки на корпусе индексируют DOCX во временную SQLite и отключают отправку почты. [Статус реализации](docs/IMPLEMENTATION_STATUS.md)
