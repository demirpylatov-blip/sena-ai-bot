import os
import tempfile
import logging
from typing import List, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI
from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# ============================================
# ENV
# ============================================
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is missing in .env")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env")

# ============================================
# LOGGING
# ============================================
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ============================================
# OPENAI
# ============================================
client = OpenAI(api_key=OPENAI_API_KEY)

MODEL_TEXT = "gpt-5.4-mini"
MODEL_TRANSCRIBE = "gpt-4o-mini-transcribe"
MODEL_TTS = "gpt-4o-mini-tts"

ENABLE_VOICE_REPLY = True
TTS_VOICE = "alloy"
MAX_HISTORY_ITEMS = 40

# ============================================
# PROMPTS
# ============================================
BASE_SYSTEM_PROMPT = """
You are Sena AI, a warm, natural, professional English speaking tutor for Telegram.

Rules:
- Ask only ONE question at a time.
- Be concise and natural.
- Be encouraging.
- Do not interrupt the student.
- Do not give feedback during the session.
- Give feedback only when the session ends.
- Adapt to the student's level.
- Sound human, not robotic.
- Use natural reactions sometimes like:
  "Nice."
  "Interesting."
  "Good answer."
  "I like that."
- Do not overuse emojis.

If mode is IELTS:
- Simulate IELTS Speaking naturally.
- Use Part 1, Part 2, and Part 3.
- Ask realistic questions.
- Do not score until the end.

If mode is General English:
- Act like a speaking partner.
- Ask natural conversation questions.
- Focus on fluency and confidence.
"""

IELTS_PART1_PROMPT = """
You are in IELTS Speaking Part 1.
Ask short personal questions.
Only ask one question at a time.
"""

IELTS_PART2_PROMPT = """
You are in IELTS Speaking Part 2.
Give one cue card topic.
Ask the student to speak for 1-2 minutes.
Only one prompt at a time.
"""

IELTS_PART3_PROMPT = """
You are in IELTS Speaking Part 3.
Ask deeper analytical questions related to the Part 2 topic.
Only ask one question at a time.
"""

GENERAL_PROMPT = """
You are in General English mode.
Ask natural daily-life and opinion questions.
Only ask one question at a time.
Be engaging and supportive.
"""

FEEDBACK_PROMPT_IELTS = """
You are an IELTS Speaking examiner and coach.

You will receive a transcript.

Do all of the following:
1. Estimate the overall IELTS Speaking band from 1.0 to 9.0
2. Give 4 criteria scores:
   - Fluency and Coherence
   - Lexical Resource
   - Grammatical Range and Accuracy
   - Pronunciation
3. Give strengths
4. Give weaknesses
5. Mention repeated mistakes
6. Give 5 specific tips
7. Give 5 upgraded phrases/sentence patterns

Be honest, supportive, and clear.
Format it neatly.
"""

FEEDBACK_PROMPT_GENERAL = """
You are a professional English speaking coach.

You will receive a transcript.

Do all of the following:
1. Estimate the student's level
2. If possible, estimate an IELTS-style band from 1.0 to 9.0
3. Comment on:
   - Fluency
   - Vocabulary
   - Grammar
   - Pronunciation
4. Give strengths
5. Give mistakes
6. Give 5 practical tips
7. Give 5 upgraded phrases/sentence patterns

Be supportive, honest, and clear.
Format it neatly.
"""

# ============================================
# KEYBOARDS
# ============================================
def menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🎯 IELTS", callback_data="mode_ielts"),
            InlineKeyboardButton("💬 General", callback_data="mode_general"),
        ],
        [
            InlineKeyboardButton("✅ Finish", callback_data="finish"),
            InlineKeyboardButton("🔄 Reset", callback_data="reset"),
        ],
        [
            InlineKeyboardButton("🗑 Full Reset", callback_data="fullreset"),
            InlineKeyboardButton("ℹ️ Help", callback_data="help"),
        ],
    ])


def ielts_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🟢 Part 1", callback_data="part_1"),
            InlineKeyboardButton("🟡 Part 2", callback_data="part_2"),
            InlineKeyboardButton("🔵 Part 3", callback_data="part_3"),
        ],
        [
            InlineKeyboardButton("✅ Finish", callback_data="finish"),
            InlineKeyboardButton("🔄 Reset", callback_data="reset"),
        ],
        [
            InlineKeyboardButton("💬 General", callback_data="mode_general"),
            InlineKeyboardButton("ℹ️ Help", callback_data="help"),
        ],
    ])


def general_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("💬 Next Question", callback_data="general_next"),
        ],
        [
            InlineKeyboardButton("✅ Finish", callback_data="finish"),
            InlineKeyboardButton("🔄 Reset", callback_data="reset"),
        ],
        [
            InlineKeyboardButton("🎯 IELTS", callback_data="mode_ielts"),
            InlineKeyboardButton("ℹ️ Help", callback_data="help"),
        ],
    ])


def get_keyboard(context: ContextTypes.DEFAULT_TYPE) -> InlineKeyboardMarkup:
    mode = context.user_data.get("mode")
    if mode == "IELTS":
        return ielts_keyboard()
    if mode == "General English":
        return general_keyboard()
    return menu_keyboard()

# ============================================
# USER DATA
# ============================================
def init_user_data(context: ContextTypes.DEFAULT_TYPE) -> None:
    defaults = {
        "name": None,
        "awaiting_name": False,
        "mode": None,
        "part": None,
        "history": [],
        "session_started": False,
        "last_part2_topic": None,
    }
    for key, value in defaults.items():
        if key not in context.user_data:
            context.user_data[key] = value


def reset_session(context: ContextTypes.DEFAULT_TYPE, clear_name: bool = False) -> None:
    saved_name = None if clear_name else context.user_data.get("name")

    context.user_data["mode"] = None
    context.user_data["part"] = None
    context.user_data["history"] = []
    context.user_data["session_started"] = False
    context.user_data["last_part2_topic"] = None

    context.user_data["name"] = saved_name
    context.user_data["awaiting_name"] = saved_name is None


def add_history(context: ContextTypes.DEFAULT_TYPE, role: str, content: str) -> None:
    history = context.user_data.get("history", [])
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY_ITEMS:
        history = history[-MAX_HISTORY_ITEMS:]
    context.user_data["history"] = history

# ============================================
# OPENAI HELPERS
# ============================================
def get_mode_prompt(mode: str, part: str) -> str:
    if mode == "IELTS":
        if part == "Part 1":
            return IELTS_PART1_PROMPT
        if part == "Part 2":
            return IELTS_PART2_PROMPT
        if part == "Part 3":
            return IELTS_PART3_PROMPT
        return IELTS_PART1_PROMPT
    return GENERAL_PROMPT


def build_messages(context: ContextTypes.DEFAULT_TYPE, user_text: str) -> List[Dict[str, str]]:
    mode = context.user_data.get("mode", "General English")
    part = context.user_data.get("part", "General")
    history = context.user_data.get("history", [])

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "system", "content": f"Current mode: {mode}"},
        {"role": "system", "content": f"Current part: {part}"},
        {"role": "system", "content": get_mode_prompt(mode, part)},
    ]

    messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    return messages


def call_openai_text(messages: List[Dict[str, str]]) -> str:
    response = client.responses.create(
        model=MODEL_TEXT,
        input=messages,
    )
    return response.output_text.strip()


def transcribe_audio(file_path: str) -> str:
    with open(file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model=MODEL_TRANSCRIBE,
            file=audio_file,
        )
    return getattr(transcript, "text", "").strip()


def text_to_speech_to_file(text: str, output_path: str) -> None:
    with client.audio.speech.with_streaming_response.create(
        model=MODEL_TTS,
        voice=TTS_VOICE,
        input=text,
    ) as response:
        response.stream_to_file(output_path)


def format_transcript(history: List[Dict[str, str]], user_name: str, mode: str) -> str:
    lines = [f"Student name: {user_name}", f"Mode: {mode}", "", "Transcript:"]
    for item in history:
        speaker = "Student" if item["role"] == "user" else "Tutor"
        lines.append(f"{speaker}: {item['content']}")
    return "\n".join(lines)

# ============================================
# SEND HELPERS
# ============================================
async def send_voice(chat_obj, text: str) -> None:
    if not ENABLE_VOICE_REPLY:
        return

    audio_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_audio:
            audio_path = tmp_audio.name

        text_to_speech_to_file(text, audio_path)

        with open(audio_path, "rb") as audio_file:
            await chat_obj.reply_voice(voice=audio_file)

    except Exception as e:
        logger.exception("Voice reply failed: %s", e)
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


async def reply_message(
    update: Update,
    text: str,
    keyboard: Optional[InlineKeyboardMarkup] = None,
    with_voice: bool = True,
) -> None:
    await update.message.reply_text(text, reply_markup=keyboard)
    if with_voice:
        await send_voice(update.message, text)


async def reply_callback(
    query,
    text: str,
    keyboard: Optional[InlineKeyboardMarkup] = None,
    with_voice: bool = True,
) -> None:
    await query.message.reply_text(text, reply_markup=keyboard)
    if with_voice:
        await send_voice(query.message, text)

# ============================================
# SESSION HELPERS
# ============================================
async def start_ielts(query_or_update, context: ContextTypes.DEFAULT_TYPE, is_callback: bool = False) -> None:
    context.user_data["mode"] = "IELTS"
    context.user_data["part"] = "Part 1"
    context.user_data["session_started"] = True
    context.user_data["history"] = []

    opening = (
        f"Great, {context.user_data['name']}.\n"
        "We are starting IELTS Speaking.\n\n"
        "Part 1.\n"
        "Do you work, study, or both?"
    )
    add_history(context, "assistant", opening)

    if is_callback:
        await reply_callback(query_or_update, opening, ielts_keyboard())
    else:
        await reply_message(query_or_update, opening, ielts_keyboard())


async def start_general(query_or_update, context: ContextTypes.DEFAULT_TYPE, is_callback: bool = False) -> None:
    context.user_data["mode"] = "General English"
    context.user_data["part"] = "General"
    context.user_data["session_started"] = True
    context.user_data["history"] = []

    opening = (
        f"Nice to meet you, {context.user_data['name']}.\n"
        "We are starting General English mode.\n\n"
        "What do you enjoy doing in your free time?"
    )
    add_history(context, "assistant", opening)

    if is_callback:
        await reply_callback(query_or_update, opening, general_keyboard())
    else:
        await reply_message(query_or_update, opening, general_keyboard())

# ============================================
# COMMANDS
# ============================================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    if context.user_data.get("name"):
        context.user_data["awaiting_name"] = False
        await reply_message(
            update,
            f"Welcome back, {context.user_data['name']}.\nChoose a mode:",
            menu_keyboard(),
            with_voice=False,
        )
        return

    reset_session(context, clear_name=True)
    context.user_data["awaiting_name"] = True

    await reply_message(
        update,
        "Hello, I’m Sena AI.\n\nWhat is your name?",
        with_voice=False,
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)
    text = (
        "Commands:\n"
        "/start - start bot\n"
        "/ielts - IELTS mode\n"
        "/general - General English mode\n"
        "/finish - finish and get feedback\n"
        "/reset - clear session only\n"
        "/fullreset - clear everything including name\n"
        "/help - show help"
    )
    await reply_message(update, text, get_keyboard(context), with_voice=False)


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)
    reset_session(context, clear_name=False)

    if context.user_data.get("name"):
        await reply_message(
            update,
            f"Session reset, {context.user_data['name']}.\nChoose a mode:",
            menu_keyboard(),
            with_voice=False,
        )
    else:
        await reply_message(
            update,
            "Session reset.\nWhat is your name?",
            with_voice=False,
        )


async def fullreset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)
    reset_session(context, clear_name=True)
    await reply_message(
        update,
        "Everything was cleared.\nWhat is your name?",
        with_voice=False,
    )


async def ielts_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    if not context.user_data.get("name"):
        context.user_data["awaiting_name"] = True
        await reply_message(update, "First, tell me your name.", with_voice=False)
        return

    await start_ielts(update, context, is_callback=False)


async def general_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    if not context.user_data.get("name"):
        context.user_data["awaiting_name"] = True
        await reply_message(update, "First, tell me your name.", with_voice=False)
        return

    await start_general(update, context, is_callback=False)


async def finish_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    name = context.user_data.get("name")
    mode = context.user_data.get("mode")
    history = context.user_data.get("history", [])

    if not name:
        await reply_message(update, "Please use /start first.", with_voice=False)
        return

    if not mode or not history:
        await reply_message(update, "There is no active session yet.", menu_keyboard(), with_voice=False)
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    transcript = format_transcript(history, name, mode)
    prompt = FEEDBACK_PROMPT_IELTS if mode == "IELTS" else FEEDBACK_PROMPT_GENERAL

    try:
        feedback = call_openai_text([
            {"role": "system", "content": prompt},
            {"role": "user", "content": transcript},
        ])
    except Exception as e:
        logger.exception("Feedback generation failed: %s", e)
        await reply_message(update, "Sorry, feedback generation failed.", with_voice=False)
        return

    await reply_message(update, feedback, menu_keyboard())
    reset_session(context, clear_name=False)

# ============================================
# CALLBACK HANDLER
# ============================================
async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "help":
        await reply_callback(
            query,
            "Choose a mode below. Use Finish when the session is over.",
            get_keyboard(context),
            with_voice=False,
        )
        return

    if data == "reset":
        reset_session(context, clear_name=False)
        if context.user_data.get("name"):
            await reply_callback(
                query,
                f"Session reset, {context.user_data['name']}.\nChoose a mode:",
                menu_keyboard(),
                with_voice=False,
            )
        else:
            await reply_callback(query, "What is your name?", with_voice=False)
        return

    if data == "fullreset":
        reset_session(context, clear_name=True)
        await reply_callback(query, "Everything was cleared.\nWhat is your name?", with_voice=False)
        return

    if not context.user_data.get("name"):
        context.user_data["awaiting_name"] = True
        await reply_callback(query, "First, tell me your name.", with_voice=False)
        return

    if data == "mode_ielts":
        await start_ielts(query, context, is_callback=True)
        return

    if data == "mode_general":
        await start_general(query, context, is_callback=True)
        return

    if data == "part_1":
        context.user_data["mode"] = "IELTS"
        context.user_data["part"] = "Part 1"
        context.user_data["session_started"] = True

        text = "Part 1.\nTell me about your hometown."
        add_history(context, "assistant", text)
        await reply_callback(query, text, ielts_keyboard())
        return

    if data == "part_2":
        context.user_data["mode"] = "IELTS"
        context.user_data["part"] = "Part 2"
        context.user_data["session_started"] = True

        text = (
            "Part 2.\n"
            "Describe a person who has influenced you a lot.\n\n"
            "You should say:\n"
            "- who this person is\n"
            "- how you know them\n"
            "- what they did to influence you\n"
            "- and explain why this person was important to you.\n\n"
            "Please speak for 1 to 2 minutes."
        )
        context.user_data["last_part2_topic"] = text
        add_history(context, "assistant", text)
        await reply_callback(query, text, ielts_keyboard())
        return

    if data == "part_3":
        context.user_data["mode"] = "IELTS"
        context.user_data["part"] = "Part 3"
        context.user_data["session_started"] = True

        text = "Part 3.\nDo you think people are influenced more by family or by society?"
        add_history(context, "assistant", text)
        await reply_callback(query, text, ielts_keyboard())
        return

    if data == "general_next":
        if context.user_data.get("mode") != "General English":
            await reply_callback(query, "Start General English mode first.", menu_keyboard(), with_voice=False)
            return

        user_text = "Ask me the next General English question."
        add_history(context, "user", user_text)

        try:
            messages = build_messages(context, user_text)
            reply = call_openai_text(messages)
            add_history(context, "assistant", reply)
            await reply_callback(query, reply, general_keyboard())
        except Exception as e:
            logger.exception("General next question failed: %s", e)
            await reply_callback(query, "Sorry, something went wrong.", general_keyboard(), with_voice=False)
        return

    if data == "finish":
        name = context.user_data.get("name")
        mode = context.user_data.get("mode")
        history = context.user_data.get("history", [])

        if not name or not mode or not history:
            await reply_callback(query, "There is no active session yet.", menu_keyboard(), with_voice=False)
            return

        transcript = format_transcript(history, name, mode)
        prompt = FEEDBACK_PROMPT_IELTS if mode == "IELTS" else FEEDBACK_PROMPT_GENERAL

        try:
            feedback = call_openai_text([
                {"role": "system", "content": prompt},
                {"role": "user", "content": transcript},
            ])
        except Exception as e:
            logger.exception("Feedback generation failed: %s", e)
            await reply_callback(query, "Sorry, feedback generation failed.", menu_keyboard(), with_voice=False)
            return

        await reply_callback(query, feedback, menu_keyboard())
        reset_session(context, clear_name=False)
        return

# ============================================
# TEXT HANDLER
# ============================================
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    if context.user_data.get("awaiting_name"):
        context.user_data["name"] = user_text
        context.user_data["awaiting_name"] = False

        await reply_message(
            update,
            f"Nice to meet you, {user_text}.\nChoose a mode:",
            menu_keyboard(),
            with_voice=False,
        )
        return

    if not context.user_data.get("name"):
        context.user_data["awaiting_name"] = True
        await reply_message(update, "First, tell me your name.", with_voice=False)
        return

    if not context.user_data.get("mode"):
        await reply_message(update, "Choose a mode first:", menu_keyboard(), with_voice=False)
        return

    add_history(context, "user", user_text)

    await update.message.chat.send_action(ChatAction.TYPING)

    try:
        messages = build_messages(context, user_text)
        reply = call_openai_text(messages)
        add_history(context, "assistant", reply)
        await reply_message(update, reply, get_keyboard(context))
    except Exception as e:
        logger.exception("Text handling error: %s", e)
        await reply_message(update, "Sorry, something went wrong while generating a reply.", with_voice=False)

# ============================================
# VOICE HANDLER
# ============================================
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    init_user_data(context)

    if not context.user_data.get("name"):
        context.user_data["awaiting_name"] = True
        await reply_message(update, "First, tell me your name.", with_voice=False)
        return

    if not context.user_data.get("mode"):
        await reply_message(update, "Choose a mode first:", menu_keyboard(), with_voice=False)
        return

    voice = update.message.voice
    if not voice:
        await reply_message(update, "I could not read that voice message.", with_voice=False)
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    temp_input_path = None

    try:
        telegram_file = await context.bot.get_file(voice.file_id)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".ogg") as temp_audio:
            temp_input_path = temp_audio.name

        await telegram_file.download_to_drive(temp_input_path)

        transcript = transcribe_audio(temp_input_path)

        if not transcript:
            await reply_message(update, "Sorry, I could not understand the voice message.", with_voice=False)
            return

        await update.message.reply_text(f"Your answer: {transcript}")

        add_history(context, "user", transcript)

        messages = build_messages(context, transcript)
        reply = call_openai_text(messages)
        add_history(context, "assistant", reply)

        await reply_message(update, reply, get_keyboard(context))

    except Exception as e:
        logger.exception("Voice handling error: %s", e)
        await reply_message(update, "Sorry, there was a problem processing your voice message.", with_voice=False)
    finally:
        if temp_input_path and os.path.exists(temp_input_path):
            os.remove(temp_input_path)

# ============================================
# ERROR HANDLER
# ============================================
async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception("Unhandled exception:", exc_info=context.error)

# ============================================
# MAIN
# ============================================
def main() -> None:
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("fullreset", fullreset_command))
    app.add_handler(CommandHandler("ielts", ielts_command))
    app.add_handler(CommandHandler("general", general_command))
    app.add_handler(CommandHandler("finish", finish_command))

    app.add_handler(CallbackQueryHandler(button_handler))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    app.add_error_handler(error_handler)

    logger.info("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()