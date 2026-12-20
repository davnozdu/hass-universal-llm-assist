"""Constants for the local speech engines (recognition and synthesis on this machine)."""

from dataclasses import dataclass

CONF_LOCAL_ENABLED = "local_voice_enabled"
CONF_ASR_LANGUAGE = "local_asr_language"
CONF_ASR_MODE = "local_asr_mode"
CONF_DENOISE = "local_denoise"
CONF_DENOISE_MODE = "local_denoise_mode"
DENOISE_DPDFNET = "dpdfnet"
DENOISE_SPECTRAL = "spectral"
CONF_VOICE = "local_voice"
CONF_SPEED = "local_speed"
CONF_THREADS = "local_threads"
CONF_LISTEN_CUE = "local_listen_cue"

ASR_MODE_ACCURATE = "accurate"
ASR_MODE_FAST = "fast"
ASR_BEAM = {ASR_MODE_ACCURATE: 4, ASR_MODE_FAST: 1}

# Recognition languages of the en-ru-uk model; "auto" lets the model pick among them.
ASR_LANGUAGES = ["ru", "en", "uk"]
ASR_AUTO = "auto"

TTS_LANGUAGES = ["ru"]
VOICES = {
    "xenia": "Ксения (xenia)",
    "baya": "Бая (baya)",
    "kseniya": "Ксения 2 (kseniya)",
    "aidar": "Айдар (aidar)",
    "eugene": "Евгений (eugene)",
}

DEFAULTS = {
    CONF_LOCAL_ENABLED: False,
    CONF_ASR_LANGUAGE: "ru",
    CONF_ASR_MODE: ASR_MODE_ACCURATE,
    CONF_DENOISE: True,
    CONF_DENOISE_MODE: DENOISE_DPDFNET,
    CONF_VOICE: "xenia",
    CONF_SPEED: 1.0,
    CONF_THREADS: 4,
    CONF_LISTEN_CUE: True,
}

MODELS_DIR = "local_voice"
RELEASE_URL = "https://github.com/davnozdu/hass-universal-llm-assist/releases/download/models-v1/"
# Запасное место для модели намерений: тот же файл .gguf без архива, в релизе
# models-v2 на GitHub. Сверяется тем же sha256, что и файл с HuggingFace.
MIRROR_URL = "https://github.com/davnozdu/hass-universal-llm-assist/releases/download/models-v2/"


@dataclass(frozen=True)
class ModelFile:
    """A model downloaded on first setup.

    Основной путь — прямой файл по адресу url (например, с HuggingFace), тогда
    sha256 сверяется с самим файлом. Если он не ответил, тот же файл берётся по
    адресу mirror (релиз на GitHub) с той же проверкой. Последний путь — gzip из
    релиза models-v1: архив проверяется по gz_sha256 и распаковывается.
    """

    name: str
    gz_sha256: str
    sha256: str
    url: str = ""
    mirror: str = ""


MODEL_ASR = ModelFile(
    "en-ru-uk.tzf",
    "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
)
MODEL_VAD = ModelFile(
    "silero_vad.onnx",
    "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
    "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
)
MODEL_TTS = ModelFile(
    "silero_v56_q8.bin",
    "647c2a1aef7c6cde973f91b61c79ef05a0917489ba5b4c57b82229b3657ebfd1",
    "1efe0e1c89a1e462bb19128898927e740fbf7143e6bc878824dc200ac18e2e07",
)
MODEL_INTENT = ModelFile(
    # v6: дообучение v5 на реальных фразах (B). Формат промпта тот же (model_prompt.py),
    # имя другое — v5 остаётся на диске как запасной вариант.
    "functiongemma-ha-ru-v6-q8_0.gguf",
    # Архива в релизе пока нет: если HuggingFace не ответил, файл кладут руками.
    "",
    "7c9fb8f23121f892262b6e21053a801a0e295fb2be729ce29678e0287b066a41",
    "https://huggingface.co/davnozdubv/functiongemma-ha-ru/resolve/main/functiongemma-ha-ru-v6-q8_0.gguf",
    MIRROR_URL + "functiongemma-ha-ru-v6-q8_0.gguf",
)
MODELS = (MODEL_ASR, MODEL_VAD, MODEL_TTS)
INTENT_MODELS = (MODEL_INTENT,)
INTENT_BINARY = "llama-server"
# Отдельная сборка того же сервера с Vulkan: кладётся рядом, в релиз не входит.
INTENT_BINARY_VULKAN = "llama-server-vulkan"
