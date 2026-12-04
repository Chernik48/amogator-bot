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
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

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

INSTRUCTIONS_FILE = Path(os.getenv("INSTRUCTIONS_FILE", "instructions.txt"))


def _load_instructions() -> str:
    """Читает системную инструкцию из файла."""
    try:
        if INSTRUCTIONS_FILE.exists():
            txt = INSTRUCTIONS_FILE.read_text(encoding="utf-8").strip()
            if txt:
                return txt
    except OSError as exc:
        log.warning("Не удалось прочитать инструкцию: %s", exc)
    return ""


BASE_RULES = (
    "\n\n---\n"
    "Правила вывода (важнее всего остального):\n"
    "1. Отвечай клиенту на русском, кратко и по делу, от лица компании («мы»).\n"
    "2. Никогда не показывай клиенту служебные уведомления, внутренние рекомендации, "
    "названия подобранных виджетов (если клиент их не называл сам), ссылки на них, "
    "себестоимость и партнёрские условия.\n"
    "3. Не выдумывай цены, сроки, ссылки, данные и статусы.\n"
    "4. Если для ответа не хватает фактов из базы знаний или инструкции — "
    "верни ровно одно слово: НЕ_ЗНАЮ\n"
    "5. Не упоминай «базу знаний», «материалы» и то, что ты ИИ."
)


def build_system_prompt() -> str:
    parts = [p for p in (_load_instructions(),) if p]
    return "\n\n".join(parts) + BASE_RULES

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
        self.paused_all: bool = False
        self.paused_chats: set[int] = set()
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.items = data.get("pending", [])
                self.paused_all = data.get("paused_all", False)
                self.paused_chats = set(data.get("paused_chats", []))
            except (json.JSONDecodeError, OSError):
                self.items = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "pending": self.items,
                    "paused_all": self.paused_all,
                    "paused_chats": sorted(self.paused_chats),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # --- пауза ---
    def pause(self, chat_id: int | None = None) -> None:
        if chat_id is None:
            self.paused_all = True
        else:
            self.paused_chats.add(chat_id)
        self._save()

    def resume(self, chat_id: int | None = None) -> None:
        if chat_id is None:
            self.paused_all = False
            self.paused_chats.clear()
        else:
            self.paused_chats.discard(chat_id)
        self._save()

    def is_paused(self, chat_id: int) -> bool:
        return self.paused_all or chat_id in self.paused_chats

    def status_text(self) -> str:
        if self.paused_all:
            return "⛔ <b>ОСТАНОВЛЕН</b> (во всех чатах)"
        if self.paused_chats:
            return f"⏸ Пауза в чатах: {len(self.paused_chats)}"
        return "✅ <b>Работает</b>"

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


async def _log_every_update(handler, event, data):
    """Логирует КАЖДЫЙ апдейт до фильтров."""
    try:
        msg = getattr(event, "message", None)
        if msg is not None:
            log.info("!!UPDATE message chat=%s type=%s text=%r",
                     msg.chat.id, msg.chat.type, (msg.text or "")[:80])
        else:
            log.info("!!UPDATE %s", type(event).__name__)
    except Exception as exc:  # noqa: BLE001
        log.warning("log update failed: %s", exc)
    return await handler(event, data)


dp.update.outer_middleware(_log_every_update)
client = AsyncOpenAI(api_key=AI_KEY, base_url=AI_BASE_URL)

KB: list[dict] = []
store = Pending(STATE_FILE)
bot_username = ""
bot_id = 0




def is_owner(m: Message) -> bool:
    """Владелец — по автору сообщения (работает и в группах)."""
    if OWNER_ID == 0:
        return False
    if m.from_user and m.from_user.id == OWNER_ID:
        return True
    return m.chat.id == OWNER_ID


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
    """В личке и в группах отвечаем всем (privacy выключен)."""
    return True


# Сообщения-«пустышки», на которые не надо реагировать.
IGNORE_PATTERNS = {
    "ок", "окей", "ok", "ок!", "спасибо", "спс", "спасибо!", "благодарю",
    "привет", "привет!", "здравствуйте", "здравствуйте!", "добрый день",
    "добрый вечер", "доброе утро", "хай", "+", "-", "?", "??", "да", "нет",
    "понял", "понял!", "понятно", "ясно", "хорошо", "супер", "класс",
}


def is_meaningful(m: Message) -> bool:
    """Стоит ли вообще отвечать на это сообщение."""
    text = (m.text or "").strip()
    if not text:
        return bool(m.photo or m.video or m.voice or m.document
                    or m.video_note or m.animation)
    low = text.lower().strip(" .,!?")
    if low in IGNORE_PATTERNS:
        return False
    # сигналы проблемы/вопроса — даже в короткой фразе
    triggers = ("не работ", "не груз", "не приход", "не пришл", "не открыв",
                "ошибк", "ошибка", "сломал", "завис", "баг", "глюч",
                "помоги", "помогите", "подскажи", "подскажите", "как ",
                "где ", "почему", "что делать", "не могу", "не получает")
    if any(t in low for t in triggers):
        return True
    # короткие сообщения (менее 3 слов) без вопросительного знака — не трогаем
    if len(low.split()) < 3 and "?" not in text:
        return False
    return True


def clean_question(m: Message) -> str:
    text = (m.text or "").strip()
    if is_mentioned(m):
        for e in m.entities or []:
            if e.type in ("mention", "text_mention"):
                text = (text[:e.offset] + " " + text[e.offset + e.length:]).strip()
    return " ".join(text.split())


async def ask_ai(question: str, context: str) -> str | None:
    system_prompt = build_system_prompt()
    try:
        resp = await client.chat.completions.create(
            model=AI_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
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


async def notify_owner(chat_id: int, question: str) -> None:
    """Зовём владельца: присылаем вопрос клиента в личку."""
    text = (
        "🆘 <b>Не знаю ответа — нужна твоя помощь</b>\n\n"
        f"<b>Клиент:</b> <code>{chat_id}</code>\n"
        f"<b>Вопрос:</b>\n{html.escape(question)}\n\n"
        "Ответь <b>реплаем</b> на это сообщение — перешлю ответ клиенту."
    )
    try:
        sent = await bot.send_message(OWNER_ID, text, parse_mode="HTML")
        store.add({
            "id": uuid.uuid4().hex[:12],
            "client_chat_id": chat_id,
            "question": question,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notify_msg_id": sent.message_id,
        })
    except Exception as exc:  # noqa: BLE001
        log.exception("Не смог уведомить владельца: %s", exc)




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


async def _reply_owner(m: Message, text: str) -> None:
    """Ответ владельцу: в личке — там же, в группе — в личку (клиенты не видят)."""
    if m.chat.type == "private":
        await m.answer(text, parse_mode="HTML")
    else:
        try:
            await bot.send_message(OWNER_ID, text, parse_mode="HTML")
            # тихо удаляем команду владельца из группы, если можем
            try:
                await m.delete()
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            log.exception("Не смог ответить владельцу: %s", exc)


def control_kb(chat_id: int) -> InlineKeyboardMarkup:
    """Кнопки управления ботом."""
    paused = store.is_paused(chat_id)
    rows = [
        [
            InlineKeyboardButton(
                text="▶️ Включить" if paused else "⏸ Стоп (этот чат)",
                callback_data="resume_chat" if paused else "pause_chat",
            )
        ],
        [
            InlineKeyboardButton(text="⏸ Стоп везде", callback_data="pause_all"),
            InlineKeyboardButton(text="▶️ Включить везде", callback_data="resume_all"),
        ],
        [InlineKeyboardButton(text="📊 Статус", callback_data="status")],
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


@dp.message(Command("stop"))
async def cmd_stop(m: Message) -> None:
    """Стоп: /stop — в этом чате, /stop all — везде."""
    if not is_owner(m):
        return
    arg = (m.text or "").split()
    if len(arg) > 1 and arg[1].lower() == "all":
        store.pause(None)
        await _reply_owner(m, "⛔ Бот <b>остановлен во всех чатах</b>.\nВключить: /start")
        return
    store.pause(m.chat.id)
    where = "в этом чате" if m.chat.type != "private" else "в личке"
    await _reply_owner(m, f"⏸ Бот <b>на паузе {where}</b>.\nВключить: /start")


@dp.message(Command("start"))
async def cmd_start(m: Message) -> None:
    if OWNER_ID == 0:
        await m.answer(
            f"Твой Telegram ID: <code>{m.chat.id}</code>", parse_mode="HTML"
        )
        return
    if is_owner(m):
        store.resume(m.chat.id)
        if m.chat.type == "private":
            await m.answer(
                "▶️ <b>Бот включён.</b>\n\n" + store.status_text(),
                parse_mode="HTML",
                reply_markup=control_kb(m.chat.id),
            )
        else:
            await _reply_owner(
                m, f"▶️ <b>Бот включён в чате</b> «{html.escape(str(m.chat.title or m.chat.id))}»"
            )
    else:
        await m.answer(
            "Здравствуйте! 👋 Отвечу на вопросы про AmoCRM. "
            "Если что-то не работает — опишите проблему или пришлите скриншот."
        )


@dp.message(Command("status"))
async def cmd_status(m: Message) -> None:
    if not is_owner(m):
        return
    lines = [store.status_text()]
    if store.paused_chats:
        lines.append("")
        lines.append("На паузе:")
        for cid in store.paused_chats:
            lines.append(f"  • <code>{cid}</code>")
    await _reply_owner(m, "\n".join(lines))


@dp.message(Command("control", "menu", "bot"))
async def cmd_control(m: Message) -> None:
    if not is_owner(m):
        return
    await m.answer(
        "🎛 <b>Управление ботом</b>\n\n" + store.status_text(),
        parse_mode="HTML",
        reply_markup=control_kb(m.chat.id),
    )


@dp.callback_query()
async def on_control(cq: CallbackQuery) -> None:
    if cq.from_user.id != OWNER_ID:
        await cq.answer("Управлять может только владелец.")
        return
    data = cq.data or ""
    if data == "pause_chat":
        store.pause(cq.message.chat.id)
        txt = "⏸ Бот остановлен в этом чате."
    elif data == "resume_chat":
        store.resume(cq.message.chat.id)
        txt = "▶️ Бот включён в этом чате."
    elif data == "pause_all":
        store.pause(None)
        txt = "⛔ Бот остановлен везде."
    elif data == "resume_all":
        store.resume(None)
        txt = "▶️ Бот включён везде."
    elif data == "status":
        txt = store.status_text()
    else:
        await cq.answer()
        return
    try:
        await cq.message.edit_text(
            f"🎛 <b>Управление ботом</b>\n\n{txt}",
            parse_mode="HTML",
            reply_markup=control_kb(cq.message.chat.id),
        )
    except Exception:  # noqa: BLE001 — текст мог не измениться
        pass
    await cq.answer("Готово")


@dp.message(F.chat.id == OWNER_ID, F.chat.type == "private")
async def owner_message(m: Message) -> None:
    """Личка владельца: ответ на уведомление пересылается клиенту."""
    if not m.text or m.text.startswith("/"):
        return
    entry = None
    if m.reply_to_message:
        entry = store.find(m.reply_to_message.message_id)
    if entry is None and len(store.items) == 1:
        entry = store.items[0]
    if entry is None:
        return  # просто сообщение в личку — не мешаем
    try:
        await bot.send_message(entry["client_chat_id"], m.text)
        await m.answer("✅ Ответ переслан клиенту.")
        store.remove(entry["id"])
    except Exception as exc:  # noqa: BLE001
        log.exception("Не смог переслать: %s", exc)
        await m.answer("❌ Не удалось переслать ответ.")


def _head(m: Message) -> str:
    """Короткая шапка: кто и откуда пишет."""
    user = m.from_user
    who = ""
    if user:
        name = " ".join(x for x in [user.first_name, user.last_name] if x)
        who = html.escape(name)
        if user.username:
            who += f" (@{user.username})"
    chat = m.chat
    where = html.escape(str(chat.title or chat.full_name or chat.id))
    parts = [f"<b>От:</b> {who or 'неизвестно'}"]
    if chat.type != "private":
        parts.append(f"<b>Чат:</b> {where} (<code>{chat.id}</code>)")
    else:
        parts.append(f"<b>ID:</b> <code>{chat.id}</code>")
    parts.append(f"<b>Время:</b> {datetime.now().strftime('%d.%m.%Y %H:%M')}")
    return "\n".join(parts)


async def _forward_media(m: Message, kind: str) -> None:
    """Пересылаем владельцу фото/видео/файл/голос без лишних сущностей."""
    if not OWNER_ID:
        return
    caption = (m.caption or "").strip()
    head = f"<b>{kind}</b>\n" + _head(m)
    if caption:
        head += f"\n<b>Описание:</b>\n{html.escape(caption)}"
    head += "\n\nОтветь <b>реплаем</b> — перешлю клиенту."
    try:
        if m.photo:
            await bot.send_photo(OWNER_ID, photo=m.photo[-1].file_id,
                                 caption=head[:1024], parse_mode="HTML")
        elif m.video:
            await bot.send_video(OWNER_ID, video=m.video.file_id,
                                 caption=head[:1024], parse_mode="HTML")
        elif m.animation:
            await bot.send_animation(OWNER_ID, animation=m.animation.file_id,
                                     caption=head[:1024], parse_mode="HTML")
        elif m.video_note:
            sent = await bot.send_video_note(OWNER_ID, video_note=m.video_note.file_id)
            await bot.send_message(OWNER_ID, head, parse_mode="HTML",
                                   reply_to_message_id=sent.message_id)
        elif m.voice:
            await bot.send_voice(OWNER_ID, voice=m.voice.file_id,
                                 caption=head[:1024], parse_mode="HTML")
        elif m.audio:
            await bot.send_audio(OWNER_ID, audio=m.audio.file_id,
                                 caption=head[:1024], parse_mode="HTML")
        elif m.document:
            await bot.send_document(OWNER_ID, document=m.document.file_id,
                                    caption=head[:1024], parse_mode="HTML")
        log.info("Переслал владельцу: %s от %s", kind, m.chat.id)
    except Exception as exc:  # noqa: BLE001
        log.exception("Не смог переслать %s: %s", kind, exc)


@dp.message(F.photo)
async def handle_photo(m: Message) -> None:
    if not should_answer(m) or store.is_paused(m.chat.id):
        return
    await _forward_media(m, "🖼 СКРИНШОТ")
    await m.answer("Спасибо! Скриншот получил и передал специалисту. 🙏")


@dp.message(F.video | F.animation | F.video_note)
async def handle_video(m: Message) -> None:
    if not should_answer(m) or store.is_paused(m.chat.id):
        return
    await _forward_media(m, "🎥 ВИДЕО")
    await m.answer("Спасибо! Видео получил и передал специалисту. 🙏")


@dp.message(F.voice | F.audio)
async def handle_voice(m: Message) -> None:
    if not should_answer(m) or store.is_paused(m.chat.id):
        return
    await _forward_media(m, "🎤 ГОЛОСОВОЕ")
    await m.answer("Спасибо! Получил и передал специалисту. 🙏")


@dp.message(F.document)
async def handle_document(m: Message) -> None:
    if not should_answer(m) or store.is_paused(m.chat.id):
        return
    await _forward_media(m, "📎 ФАЙЛ")
    await m.answer("Спасибо! Файл получил и передал специалисту. 🙏")


@dp.message()
async def handle_client(m: Message) -> None:
    log.info("ВХОД: chat=%s type=%s text=%r",
             m.chat.id, m.chat.type, (m.text or "")[:80])
    try:
        await _process(m)
    except Exception as exc:  # noqa: BLE001
        log.exception("ОШИБКА обработки: %s", exc)
        try:
            await m.answer("Извините, произошла ошибка. Уже передал специалисту.")
            await notify_owner(m.chat.id, f"[ОШИБКА] {m.text or ''}: {exc}")
        except Exception:  # noqa: BLE001
            pass


async def _process(m: Message) -> None:
    if not should_answer(m):
        return
    # Пауза: бот молчит, пока владелец не включит /start
    if store.is_paused(m.chat.id):
        log.info("  → на паузе")
        return
    question = clean_question(m)
    if not question:
        await m.answer("Напишите, пожалуйста, вопрос текстом.")
        return
    if OWNER_ID == 0:
        await m.answer("Бот настраивается. Напиши /start, чтобы получить свой ID.")
        return

    await bot.send_chat_action(m.chat.id, "typing")

    # Пробуем ответить сами по базе знаний (AmoCRM, портал, разделы поддержки).
    answer = await get_answer(question)
    log.info("  → ответ есть: %s", bool(answer))
    if answer:
        await m.answer(answer)
        return

    # Не знаем — зовём владельца.
    await m.answer(
        "Спасибо за вопрос! 🙏 Уточню и вернусь с ответом. "
        "Если есть скриншот или видео с ошибкой — пришлите сюда."
    )
    await notify_owner(m.chat.id, question)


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
    # Ждём сеть (на Railway бывают краткие обрывы при старте)
    me = None
    for attempt in range(1, 11):
        try:
            me = await bot.get_me()
            break
        except Exception as exc:  # noqa: BLE001
            log.warning("get_me попытка %d не удалась: %s", attempt, exc)
            await asyncio.sleep(min(attempt * 3, 20))
    if me is None:
        raise SystemExit("Не удалось подключиться к Telegram после 10 попыток")

    bot_username = me.username or ""
    bot_id = me.id
    KB = load_kb()
    log.info("Бот @%s запущен", bot_username)

    while True:
        try:
            await dp.start_polling(bot)
        except Exception as exc:  # noqa: BLE001
            log.exception("Polling упал, перезапуск через 10 сек: %s", exc)
            await asyncio.sleep(10)


if __name__ == "__main__":
    start_health()
    asyncio.run(main())
