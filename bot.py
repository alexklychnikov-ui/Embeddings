"""
Телеграм-бот-помощник с памятью в Pinecone.
Перед ответом подтягивает топ-10 релевантных воспоминаний (SearchVectors),
отвечает через LLM. Сохранение воспоминаний: /remember <текст>.
"""
import logging
import os
import sys
import time
from datetime import datetime
from typing import Optional
from uuid import uuid4

import requests

from dotenv import load_dotenv
from openai import OpenAI
import telebot

from pine import PineconeVectorClient
from test import get_embedding

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stderr,
)
log = logging.getLogger("bot")

# Конфиг из .env: размерность эмбеддингов, индекс Pinecone, сколько воспоминаний подставлять в контекст
EMBED_DIM = 1536
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "bot-memories")
NAMESPACE = "memories"
TOP_K = 10

# Ключевые слова для автосохранения: если в сообщении есть такое — сохраняем в память
IMPORTANT_KEYWORDS = [
    "запомни", "помни", "важно", "не забудь", "запиши",
    "мой", "меня зовут", "я живу", "моя работа", "мой номер",
    "люблю", "нравится", "предпочитаю", "обычно", "всегда",
]


def _auto_save_memory(
    pc: PineconeVectorClient,
    content: str,
    user_id: str,
    username: Optional[str] = None,
) -> bool:
    """
    Автосохранение важной информации из сообщения.
    Эвристика: наличие ключевых слов (запомни, мой номер, люблю и т.д.).
    Returns:
        True, если сохранили, иначе False.
    """
    if not content or len(content.strip()) < 3:
        return False
    lower = content.lower()
    if not any(kw in lower for kw in IMPORTANT_KEYWORDS):
        return False
    try:
        vec = get_embedding(content)
        mem_id = f"mem_{user_id}_{uuid4().hex}"
        pc.upsert_vector(
            mem_id,
            vec,
            metadata={
                "user_id": user_id,
                "text": content,
                "username": username or "",
                "created_at": datetime.utcnow().isoformat(),
                "source": "auto",
            },
        )
        truncated = content[:200] + ("..." if len(content) > 200 else "")
        log.info("запомнили | user_id=%s | источник=auto | текст=%s", user_id, truncated)
        return True
    except Exception as e:
        log.warning("auto_save | user_id=%s | fail: %s", user_id, e)
        return False


def _openai_client() -> OpenAI:
    """Клиент OpenAI через прокси (proxyapi.ru) для эмбеддингов и чата."""
    api_key = os.getenv("PROXY_API_KEY")
    if not api_key:
        raise RuntimeError("PROXY_API_KEY is not set in .env")
    return OpenAI(
        base_url="https://api.proxyapi.ru/openai/v1",
        api_key=api_key,
    )


def _chat(system: str, user_message: str, model: Optional[str] = None) -> str:
    """
    Один запрос к LLM. Модель из CHAT_MODEL в .env.
    Returns:
        Текст ответа ассистента.
    """
    if model is None:
        model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    client = _openai_client()
    r = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
    )
    return (r.choices[0].message.content or "").strip()


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in .env")

    # Отключаем прокси для Telegram API (иначе ProxyError при отправке в Telegram)
    import telebot.apihelper as apihelper
    apihelper.proxy = {}

    log.info("starting | index=%s namespace=%s", INDEX_NAME, NAMESPACE)
    pc = PineconeVectorClient(
        index_name=INDEX_NAME,
        dimension=EMBED_DIM,
        namespace=NAMESPACE,
    )
    bot = telebot.TeleBot(token)
    log.info("pinecone ok, polling started")

    # --- Обработчики команд ---

    @bot.message_handler(commands=["start"])
    def cmd_start(message: telebot.types.Message) -> None:
        log.info("cmd | start | user_id=%s", message.chat.id)
        bot.reply_to(
            message,
            "Привет. Я бот с памятью. Запомню по команде /remember <текст> или автоматически, "
            "если в сообщении есть слова вроде «запомни», «мой номер», «люблю» и т.п. "
            "В ответах опираюсь на сохранённые воспоминания.",
        )

    @bot.message_handler(commands=["remember"])
    def cmd_remember(message: telebot.types.Message) -> None:
        """Сохраняет текст как воспоминание: эмбеддинг + метаданные в Pinecone."""
        text = (message.text or "").replace("/remember", "").strip()
        if not text:
            bot.reply_to(message, "Напиши: /remember <что запомнить>")
            return
        user_id = str(message.chat.id)
        vec = get_embedding(text)
        mem_id = f"mem_{user_id}_{uuid4().hex}"
        pc.upsert_vector(
            mem_id,
            vec,
            metadata={
                "user_id": user_id,
                "text": text,
                "created_at": datetime.utcnow().isoformat(),
            },
        )
        truncated = text[:200] + ("..." if len(text) > 200 else "")
        log.info("запомнили | user_id=%s | источник=cmd | id=%s | текст=%s", user_id, mem_id, truncated)
        bot.reply_to(message, "Запомнил.")

    @bot.message_handler(func=lambda m: True)
    def on_message(message: telebot.types.Message) -> None:
        """Любое сообщение: автосохранение по ключевым словам → поиск топ-N воспоминаний → контекст для LLM → ответ."""
        user_id = str(message.chat.id)
        user_text = (message.text or "").strip()
        if not user_text:
            return

        log.info("message | user_id=%s | text=%s", user_id, user_text[:80] + ("..." if len(user_text) > 80 else ""))
        username = message.from_user.username if message.from_user else None
        _auto_save_memory(pc, user_text, user_id, username)

        # Поиск по векторам: топ TOP_K ближайших воспоминаний только этого пользователя
        query_vec = get_embedding(user_text)
        matches = pc.query_by_vector(
            query_vec,
            top_k=TOP_K,
            include_metadata=True,
            filter={"user_id": {"$eq": user_id}},
        )

        # Собираем текст воспоминаний в блок для системного промпта
        memory_lines = []
        for m in matches:
            meta = (m.get("metadata") or {})
            memory_lines.append(f"- {meta.get('text', '')}")
        context = "\n".join(memory_lines) if memory_lines else "(пока нет релевантных воспоминаний)"
        log.info("message | user_id=%s | совпадений в индексе (embedding)=%s", user_id, len(matches))

        system = (
            "Ты полезный телеграм-помощник. Ниже — релевантные воспоминания пользователя (топ по смыслу). "
            "Учитывай их в ответе, но не пересказывай списком.\n\nВоспоминания:\n" + context
        )
        try:
            reply = _chat(system, user_text)
            log.info("message | user_id=%s | reply_len=%s", user_id, len(reply))
        except Exception as e:
            log.exception("message | user_id=%s | llm_error", user_id)
            reply = f"Ошибка при запросе к модели: {e}"
        bot.reply_to(message, reply)

    # Переподключение при обрыве (VPN, таймаут, сброс соединения хостом)
    while True:
        try:
            bot.infinity_polling(timeout=30, long_polling_timeout=30)
        except (requests.exceptions.ConnectionError, ConnectionResetError, OSError) as e:
            log.warning("polling | connection lost: %s, reconnecting in 5s", e)
            time.sleep(5)
        except Exception as e:
            log.exception("polling | error: %s", e)
            time.sleep(10)


if __name__ == "__main__":
    main()
