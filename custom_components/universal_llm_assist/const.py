"""Constants for Universal LLM Assist."""

DOMAIN = "universal_llm_assist"
VERSION = "0.3.0"

CONF_PROVIDER = "provider"
CONF_BASE_URL = "base_url"
CONF_MODEL = "model"
CONF_CONTROL = "control_home_assistant"
CONF_THINK = "thinking_mode"
CONF_TEMPERATURE = "temperature"
CONF_MAX_TOKENS = "max_output_tokens"
CONF_AUTO_UPDATE = "auto_update"
CONF_FISH_API_KEY = "fish_api_key"
CONF_FISH_MODEL = "fish_model"
CONF_FISH_VOICE = "fish_voice"
CONF_FISH_SPEED = "fish_speed"
CONF_FISH_LATENCY = "fish_latency"
CONF_FISH_LANGUAGE = "fish_language"
CONF_FISH_TEMPERATURE = "fish_temperature"
CONF_FISH_TOP_P = "fish_top_p"
CONF_FISH_EMOTION = "fish_emotion"
CONF_LOCAL_MODEL = "local_intent_model"
CONF_LOCAL_TIMEOUT = "local_intent_timeout"
CONF_LOCAL_BUDGET = "local_intent_budget"
# Слои, отданные видеокарте: 0 — только процессор. Ненулевое значение включает
# второй движок (llama-server-vulkan) и передаётся в llama.cpp как -ngl.
CONF_LOCAL_GPU = "local_gpu_layers"
CONF_LOCAL_FAST = "local_intent_fast"
# Что модель видит: только приборы, которыми реально управляют голосом.
# Служебные поля (config/diagnostic), дубли медиаплееров OwnTone и датчики, кроме
# температуры, влажности и CO2, в промпт не попадают — список короче, ошибок меньше.
CONF_LOCAL_FILTER = "local_only_controllable"
CONF_AREA_ALIASES = "local_area_aliases"
# Второй этап — маленькая локальная модель. Выключенный этап не поднимает
# llama-server вовсе: фраза идёт в кэш команд или сразу в облако.
CONF_LOCAL_MODEL_ENABLED = "local_intent_model_enabled"
# Явное подтверждение: после команды ассистент спрашивает «Верно?» и ждёт ответа.
CONF_LOCAL_CONFIRM = "local_confirm_explicit"
# Переспрашивать и выученные команды: пока помощник полируется, спрашиваем всё.
CONF_CONFIRM_LEARNED = "local_confirm_learned"
CONFIRM_LEARNED_DEFAULT = True
CONF_CONFIRM_WINDOW = "local_confirm_window"
CONFIRM_WINDOW = 6.0
CONF_LEARNED_REVIEW = "learned_review"
LEARNED_REVIEW_OFF = "off"
LEARNED_REVIEW_DAILY = "daily"
LEARNED_REVIEW_WEEKLY = "weekly"
LEARNED_REVIEW_MONTHLY = "monthly"
CONF_LOCAL_FALLBACK = "local_cloud_fallback"
CONF_LOCAL_FALLBACK_ENTRY = "local_cloud_fallback_entry"

DEFAULT_MAX_TOKENS = 1024

PROVIDERS = {
    "ollama_cloud": ("Ollama Cloud", "https://ollama.com/v1", "gemma4:31b"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com", "deepseek-flash"),
    "groq": ("Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": (
        "Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-3.8-flash",
    ),
    "custom": ("Other OpenAI-compatible API", "", ""),
    # Runs on this machine: llama-server is started by the integration itself.
    "local": ("Local FunctionGemma (this server)", "http://127.0.0.1", "functiongemma-ha-ru"),
}

DEFAULT_PROMPT = (
    "You are a fast, capable Home Assistant voice assistant. Understand the user's "
    "intent and respond in the user's language. For a home control request, use the "
    "available Home Assistant tool immediately. Do not claim success until the tool "
    "confirms it. If a request is unclear, ask one short clarifying question. "
    "Your reply will be spoken aloud: use one brief, natural sentence, preferably "
    "under 12 words. Do not repeat the user's request, list device states, add filler, "
    "or explain your reasoning unless asked. For a successful action say only a short "
    "confirmation, such as 'Готово' or 'Свет включён'."
)

LOCAL_PROVIDER = "local"
LOCAL_MODEL_NAME = "functiongemma-ha-ru"
LOCAL_TIMEOUT = 10
# Сколько секунд ждём модель на одну фразу. Настройка: слабый сервер — больше.
LOCAL_BUDGET = 3.0
LOCAL_GPU_LAYERS = 0
LOCAL_CONTEXT = 2048
