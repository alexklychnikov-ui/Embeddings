# Embeddings

Телеграм-бот с векторной памятью: эмбеддинги через OpenAI (proxyapi.ru), хранение в Pinecone, ответы с учётом релевантных воспоминаний.

## Структура

| Файл | Назначение |
|------|------------|
| `bot.py` | Запуск бота: память в Pinecone, автосохранение по ключевым словам, поиск топ-10 воспоминаний перед ответом LLM |
| `pine.py` | Клиент Pinecone: подключение, upsert/fetch/query/delete векторов, фильтр по метаданным |
| `test.py` | Эмбеддинги: `get_embedding(text)` через proxyapi.ru |
| `pinerun.py` | Демо работы с индексом: запись векторов, поиск, удаление |
| `env.example` | Шаблон переменных окружения |
| `requirements.txt` | Зависимости Python |

## Установка

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Скопируй `env.example` в `.env` и заполни ключи:

- **PROXY_API_KEY** — ключ proxyapi.ru (эмбеддинги и чат)
- **TELEGRAM_BOT_TOKEN** — токен от @BotFather
- **PYNECONE_API_KEY** — ключ Pinecone
- **CHAT_MODEL** — модель чата (например `gpt-4o-mini`)
- **PINECONE_INDEX_NAME** — имя индекса (только `a-z`, `0-9`, `-`; при необходимости нормализуется в коде)
- **EMBEDDING_MODEL** — модель эмбеддингов (например `text-embedding-3-small`)

## Запуск

**Бот:**
```bash
python bot.py
```

Команды: `/start`, `/remember <текст>`. В обычных сообщениях бот сам сохраняет фразы с ключевыми словами (запомни, мой номер, люблю и т.д.) и перед ответом подтягивает топ-10 релевантных воспоминаний из Pinecone.

**Проверка эмбеддингов:**
```bash
python test.py
```

**Демо Pinecone (запись/поиск/удаление):**
```bash
python pinerun.py
```

## Логи

Бот пишет в stderr: старт, команды, входящие сообщения, сколько совпадений в индексе, что запомнили (источник auto/cmd), ошибки и переподключение при обрыве.

## Зависимости

- openai, python-dotenv, pinecone, pyTelegramBotAPI

Прокси для запросов к Telegram в коде отключён (`apihelper.proxy = {}`), чтобы избежать ProxyError при отправке сообщений.
