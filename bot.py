"""Telegram-бот поддержки AmoCRM (ИИ через OpenAI-совместимый API).
Работает 24/7 на бесплатном Render.com. Без компьютера и без VDS."""
from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from openai import AsyncOpenAI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("amobot")

# ---------------- конфигурация ----------------
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_KEY = os.getenv("AI_API_KEY", "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.deepseek.com").strip()
AI_MODEL = os.getenv("AI_MODEL", "deepseek-chat").strip()
OWNER_ID = int(os.getenv("OWNER_CHAT_ID", "0") or 0)
MIN_SCORE = float(os.getenv("MIN_SCORE", "1.5"))
KB_DIR = Path(os.getenv("KB_DIR", "knowledge_base"))
STATE_FILE = Path(os.getenv("STATE_FILE", "storage/pending.json"))

SYSTEM_PROMPT = (
    "Ты — ассистент компании, которая внедряет и автоматизирует AmoCRM. "
    "Отвечай на русском языке кратко, дружелюбно и по делу. "
    "Отвечай ТОЛЬКО на основе переданных материалов из базы знаний. "
    "Если в материалах нет точного ответа — верни ровно одно слово: НЕ_ЗНАЮ. "
    "Не выдумывай цены, сроки и контакты. Не упоминай, что ты ИИ."
)

STOP = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "чем", "была",
    "сам", "без", "чего", "раз", "тоже", "себе", "под", "будет", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "можно", "при", "об", "другой", "хоть",
    "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего",
    "них", "какая", "много", "разве", "три", "эту", "моя", "хорошо", "свою",
    "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой",
    "им", "более", "всегда", "конечно", "всю", "между", "сколько", "есть",
    "ваш", "ваши", "скажите", "подскажите", "хочу", "хотим", "надо",
}

SYNONYMS = {
    "ватсап": ["whatsapp", "ватсап"],
    "вотсап": ["whatsapp", "ватсап"],
    "whatsapp": ["whatsapp", "ватсап"],
    "воронка": ["воронк", "продаж"],
    "воронки": ["воронк", "продаж"],
    "воронку": ["воронк", "продаж"],
    "срок": ["срок", "дней", "недел"],
    "сроки": ["срок", "дней", "недел"],
    "сроков": ["срок", "дней", "недел"],
    "сколько": ["цен", "стоим", "срок", "дней", "стоит"],
    "цена": ["цен", "стоим", "стоит"],
    "цены": ["цен", "стоим", "стоит"],
    "стоимость": ["цен", "стоим", "стоит"],
    "стоит": ["цен", "стоим", "стоит"],
    "перенести": ["перенос", "перенес"],
    "перенос": ["перенос", "перенес"],
    "связь": ["контакт", "связ", "менеджер", "чат"],
    "связаться": ["контакт", "связ", "менеджер", "чат"],
    "телефон": ["контакт", "связ", "менеджер"],
    "услуги": ["услуг", "делаем", "настраива"],
    "работаете": ["делаем", "настраива", "подключа"],
    "делаете": ["делаем", "настраива", "подключа"],
    "интеграция": ["интеграц", "подключа"],
    "старт": ["старт", "нужно"],
    "начать": ["старт", "нужно"],
}


# ---------------- поиск по базе знаний ----------------
def normalize(s: str) -> str:
    s = s.lower().replace("ё", "е")
    out = []
    for ch in s:
        out.append(ch if (ch.isalnum() or ch.isspace()) else " ")
    return " ".join("".join(out).split())


def tokens(s: str) -> list[str]:
    return [w for w in normalize(s).split() if len(w) > 2 and w not in STOP]


def stem(w: str) -> str:
    return w[:5] if len(w) > 5 else w


def load_kb() -> list[dict]:
    """Читает все .txt/.md из папки базы знаний."""
    if not KB_DIR.exists():
        log.warning("Папка базы знаний не найдена: %s", KB_DIR)
        return []
    entries = []
    for p in sorted(KB_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".txt", ".md"):
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                continue
            # каждый абзац (раздел) — отдельная запись
            blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
            for b in blocks:
                title = ""
                body = b
                if b.startswith("#"):
                    first, _, rest = b.partition("\n")
                    title = first.lstrip("# ").strip()
                    body = rest.strip() or first.lstrip("# ").strip()
                entries.append({"title": title or body[:40], "text": body})
    log.info("База знаний: %d записей из %s", len(entries), KB_DIR)
    return entries


def score_entry(query_tokens: list[str], entry: dict) -> float:
    targets = set()
    for q in query_tokens:
        targets.add(stem(q))
        for s in SYNONYMS.get(q, []):
            targets.add(stem(s))

    entry_stems = {stem(t) for t in tokens(entry["title"] + " " + entry["text"])}
    entry_raw = normalize(entry["title"] + " " + entry["text"])
    title_stems = {stem(t) for t in tokens(entry["title"])}

    score = 0.0
    for t in targets:
        if t in entry_stems:
            score += 1
        elif len(t) >= 4 and t in entry_raw:
            score += 0.75
        if t in title_stems:
            score += 0.5
    return score


def retrieve(question: str, entries: list[dict], top_k: int = 4):
    qt = tokens(question)
    if not qt or not entries:
        return [], False
    scored = sorted(
        ((e, score_entry(qt, e)) for e in entries),
        key=lambda x: x[1],
        reverse=True,
    )
    hits = [(e, s) for e, s in scored[:top_k] if s > 0]
    strong = bool(hits) and hits[0][1] >= MIN_SCORE
    return hits, strong


# ---------------- состояние (неотвеченные вопросы) ----------------
class Pending:
    def __init__(self, path: Path):
        self.path = path
        self.items: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.items = json.loads(
                    self.path.read_text(encoding="utf-8")
                ).get("pending", [])
            except (json.JSONDecodeError, OSError):
                self.items = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"pending": self.items}, ensure_ascii=False), encoding="utf-8"
        )

    def add(self, entry: dict) -> None:
        self.items.append(entry)
        self._save()

    def find(self, msg_id: int) -> dict | None:
        return next(
            (e for e in self.items if e.get("notify_msg_id") == msg_id), None
        )

    def remove(self, pid: str) -> None:
        self.items = [e for e in self.items if e["id"] != pid]
        self._save()


# ---------------- бот ----------------
bot = Bot(token=BOT_TOKEN) if BOT_TOKEN else None
dp = Dispatcher()
client = AsyncOpenAI(api_key=AI_KEY, base_url=AI_BASE_URL)

KB: list[dict] = []
store = Pending(STATE_FILE)
bot_username = ""
bot_id = 0


def is_owner(m: Message) -> bool:
    return OWNER_ID != 0 and m.chat.id == OWNER_ID


def is_mentioned(m: Message) -> bool:
    if not m.entities or not m.text:
        return False
    for e in m.entities:
        if e.type == "mention":
            tag = m.text[e.offset:e.offset + e.length].lstrip("@").lower()
            if tag == bot_username.lower():
                return True
        elif e.type == "text_mention" and e.user and e.user.id == bot_id:
            return True
    return False


def should_answer(m: Message) -> bool:
    if m.chat.type not in ("group", "supergroup"):
        return True
    reply_to_bot = bool(
        m.reply_to_message
        and m.reply_to_message.from_user
        and m.reply_to_message.from_user.id == bot_id
    )
    return reply_to_bot or is_mentioned(m)


def clean_question(m: Message) -> str:
    text = (m.text or "").strip()
    if is_mentioned(m):
        for e in m.entities or []:
            if e.type in ("mention", "text_mention"):
                text = (text[:e.offset] + " " + text[e.offset + e.length:]).strip()
    return " ".join(text.split())


async def ask_ai(question: str, context: str) -> str | None:
    try:
        resp = await client.chat.completions.create(
            model=AI_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Вопрос клиента:\n{question}\n\n"
                        f"Материалы (используй только их):\n{context}"
                    ),
                },
            ],
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("AI error: %s", exc)
        return None

    answer = (resp.choices[0].message.content or "").strip()
    if not answer:
        return None
    if "НЕ_ЗНАЮ" in answer.upper().replace(" ", ""):
        return None
    return answer


async def get_answer(question: str) -> str | None:
    hits, strong = retrieve(question, KB)
    if not strong:
        log.info("Нет уверенного совпадения — зовём владельца")
        return None
    context = "\n\n".join(f"[{i+1}] {e['text']}" for i, (e, _) in enumerate(hits))
    return await ask_ai(question, context)


async def notify_owner(chat_id: int, question: str, pid: str) -> None:
    text = (
        "🆘 <b>Вопрос, на который я не знаю ответа</b>\n\n"
        f"<b>Клиент:</b> <code>{chat_id}</code>\n"
        f"<b>Вопрос:</b>\n{html.escape(question)}\n\n"
        f"Заявка: <code>{pid}</code>\n\n"
        "Ответь <b>реплаем</b> на это сообщение — перешлю ответ клиенту.\n"
        f"Или закрой: /close {pid}"
    )
    try:
        sent = await bot.send_message(OWNER_ID, text, parse_mode="HTML")
        store.add({
            "id": pid,
            "client_chat_id": chat_id,
            "question": question,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notify_msg_id": sent.message_id,
        })
    except Exception as exc:  # noqa: BLE001
        log.exception("Не смог уведомить владельца: %s", exc)


@dp.message(CommandStart())
async def cmd_start(m: Message) -> None:
    if OWNER_ID == 0:
        await m.answer(
            f"Твой Telegram ID: <code>{m.chat.id}</code>\n\n"
            "Добавь его в переменную OWNER_CHAT_ID на Render — и я начну "
            "присылать тебе вопросы клиентов.",
            parse_mode="HTML",
        )
        return
    if is_owner(m):
        await m.answer(
            "Привет, владелец! Я отвечаю клиентам по базе знаний.\n\n"
            "/reload — перечитать базу знаний\n"
            "/pending — открытые вопросы\n"
            "/close ID — закрыть заявку\n"
            "Что не знаю — пришлю тебе; ответь реплаем, и я перешлю клиенту."
        )
    else:
        await m.answer(
            "Здравствуйте! 👋 Отвечу на вопросы про AmoCRM и нашу автоматизацию. "
            "Напишите свой вопрос."
        )


@dp.message(Command("reload"))
async def cmd_reload(m: Message) -> None:
    if not is_owner(m):
        return
    global KB
    KB = load_kb()
    await m.answer(f"✅ База знаний перечитана: {len(KB)} записей.")


@dp.message(Command("pending"))
async def cmd_pending(m: Message) -> None:
    if not is_owner(m):
        return
    if not store.items:
        await m.answer("Открытых вопросов нет 👍")
        return
    lines = [
        f"• <code>{e['id']}</code> — клиент <code>{e['client_chat_id']}</code>: "
        f"{html.escape(e['question'][:70])}"
        for e in store.items
    ]
    await m.answer("Открытые вопросы:\n" + "\n".join(lines), parse_mode="HTML")


@dp.message(Command("close"))
async def cmd_close(m: Message) -> None:
    if not is_owner(m):
        return
    parts = (m.text or "").split()
    if len(parts) < 2:
        await m.answer("Укажи ID: /close <id>")
        return
    pid = parts[1]
    if not any(e["id"] == pid for e in store.items):
        await m.answer(f"Заявка {pid} не найдена.")
        return
    store.remove(pid)
    await m.answer(f"✅ Заявка {pid} закрыта.")


@dp.message(F.chat.id == OWNER_ID)
async def owner_message(m: Message) -> None:
    if not m.text or m.text.startswith("/"):
        return
    entry = None
    if m.reply_to_message:
        entry = store.find(m.reply_to_message.message_id)
    if entry is None and len(store.items) == 1:
        entry = store.items[0]
    if entry is None:
        if store.items:
            await m.answer(
                "Открыто несколько вопросов — ответь <b>реплаем</b> на нужный.",
                parse_mode="HTML",
            )
        else:
            await m.answer("Сейчас нет открытых вопросов от клиентов.")
        return
    try:
        await bot.send_message(entry["client_chat_id"], m.text)
        await m.answer("✅ Ответ переслан клиенту.")
        store.remove(entry["id"])
    except Exception as exc:  # noqa: BLE001
        log.exception("Не смог переслать: %s", exc)
        await m.answer("❌ Не удалось переслать ответ.")


@dp.message(F.photo)
async def handle_photo(m: Message) -> None:
    if not should_answer(m):
        return
    caption = (m.caption or "").strip()
    pid = uuid.uuid4().hex[:12]
    if OWNER_ID:
        try:
            text = (
                f"🖼 <b>Скриншот от клиента</b>\n"
                f"<b>Клиент:</b> <code>{m.chat.id}</code>\nЗаявка: <code>{pid}</code>"
            )
            if caption:
                text += f"\n<b>Подпись:</b>\n{html.escape(caption)}"
            text += "\n\nОтветь <b>реплаем</b> — перешлю клиенту."
            sent = await bot.send_photo(
                OWNER_ID, photo=m.photo[-1].file_id,
                caption=text, parse_mode="HTML",
            )
            store.add({
                "id": pid, "client_chat_id": m.chat.id,
                "question": caption or "[скриншот]",
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "notify_msg_id": sent.message_id,
            })
        except Exception as exc:  # noqa: BLE001
            log.exception("Не смог передать скриншот: %s", exc)
    await m.answer("Спасибо! Скриншот получил и передал. 🙏")


@dp.message()
async def handle_client(m: Message) -> None:
    if not should_answer(m):
        return
    question = clean_question(m)
    if not question:
        await m.answer("Напишите, пожалуйста, вопрос текстом.")
        return
    if OWNER_ID == 0:
        await m.answer("Бот настраивается. Напиши /start, чтобы получить свой ID.")
        return

    await bot.send_chat_action(m.chat.id, "typing")
    answer = await get_answer(question)
    if answer:
        await m.answer(answer)
        return

    await m.answer(
        "Спасибо за вопрос! 🙏 Сейчас уточню детали и вернусь к вам с ответом."
    )
    await notify_owner(m.chat.id, question, uuid.uuid4().hex[:12])


# ---------------- HTTP (для Render) ----------------
class Health(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def start_health() -> None:
    port = int(os.getenv("PORT", "10000"))
    srv = HTTPServer(("0.0.0.0", port), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("Health-сервер на порту %s", port)


async def main() -> None:
    global KB, bot_username, bot_id
    if not BOT_TOKEN:
        raise SystemExit("Не задан TELEGRAM_BOT_TOKEN")
    if not AI_KEY:
        raise SystemExit("Не задан AI_API_KEY")
    me = await bot.get_me()
    bot_username = me.username or ""
    bot_id = me.id
    KB = load_kb()
    log.info("Бот @%s запущен", bot_username)
    await dp.start_polling(bot)


if __name__ == "__main__":
    start_health()
    asyncio.run(main())
