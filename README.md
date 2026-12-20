# Universal LLM Assist

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Custom Home Assistant conversation integration for **Ollama Cloud, DeepSeek, Groq, Gemini**, and other OpenAI-compatible Chat Completions APIs. It receives text from an existing Assist voice pipeline, lets the model call Home Assistant's built-in Assist tools, and sends a short answer back to the pipeline. Optional **Fish Audio** text-to-speech generates the spoken answer. Optional **Local voice** runs Russian speech recognition and speech synthesis on the Home Assistant machine itself, so only the command text goes to the cloud LLM.

## Requirements

- Home Assistant Core **2026.9** or newer.
- An API key for your chosen provider and a model with **function/tool calling** support.
- The devices and scripts you want to control must be exposed to Assist. Only those exposed items are available to the model.

## Install

### HACS

Add this GitHub repository as a custom repository of type **Integration** in HACS, install *Universal LLM Assist*, and restart Home Assistant.

### Manual

Download `universal_llm_assist.zip` from a release and extract it into your Home Assistant `config` directory. The result must be `config/custom_components/universal_llm_assist/manifest.json`. Restart Home Assistant.

If making a manual backup, keep it **outside** `config/custom_components`. A folder such as `custom_components/universal_llm_assist.backup-...` can be mistaken for an integration by Home Assistant. For example, from `config`: `cp -a custom_components/universal_llm_assist universal_llm_assist-backup`.

## Configure

1. Open **Settings → Devices & services → Add integration → Universal LLM Assist**.
2. Select Ollama Cloud, DeepSeek, Groq, or Gemini and paste the corresponding API key. The official API URL is filled in automatically; you can override it.
3. Press **Считать актуальные модели / Load current models** to fetch the live catalog and select a model. The manual entry path is available if a provider does not expose a model catalog.
4. Keep **Allow Home Assistant control** on to allow the model to use the built-in Assist API. Adjust the prompt, thinking switch, temperature, and maximum output tokens as desired. Thinking is off by default. Providers that do not support the switch ignore it.
5. Open **Settings → Voice assistants**, edit your Assist pipeline, and choose the new conversation agent. Your existing speech-to-text engine can stay as it is.
6. In **Settings → Voice assistants → Expose**, expose the entities and scripts this agent should control. Give scripts clear names and descriptions so the model knows when to run them.

Open the integration's settings later to refresh the model catalog, change the model and prompt, or replace the key.

### Fish Audio speech

1. Open this integration's **Configure** menu and choose **Configure Fish Audio speech**.
2. Enter your [Fish Audio API key](https://fish.audio/app/api-keys). The default model is `s2.1-pro-free`. Set the language code, for example `ru`. The settings menu shows whether the Fish Audio and selected LLM provider keys are saved; it never shows their values.
3. To choose a voice, turn on **Load voices for selected language** in the Fish Audio settings and submit. The integration calls Fish Audio's live voice catalog with the language filter. Select a named voice, enter a test phrase, and use the browser playback link before saving. The separate **Find Fish Audio voice by language** menu offers a name filter and result pages. You can also paste a voice ID manually. With no voice ID, Fish Audio uses its default voice.
4. Set speech speed, expressiveness (`temperature`), intonation variation (`top_p`), speaking style, and latency. Speech speed accepts `1.2` and `1,2` equally (range 0.5–2). The speaking style is sent as an emotion cue in the TTS text; `none` leaves it neutral. **Balanced** is the default latency setting.
5. To hear the saved voice later, choose **Listen to voice in browser** in **Configure**. The integration generates a short MP3 and shows a five-minute playback link. Open it in a new tab to keep the Home Assistant settings open. You can also choose **Listen to a test phrase** and select a Home Assistant media player for speaker playback.
6. Select **Fish Audio** as the text-to-speech engine in the Assist pipeline. Your LLM conversation agent and speech-to-text engine remain separate selections.

The Fish Audio key is saved only in the Home Assistant config entry. The integration sends the final assistant reply to Fish Audio and returns an MP3 to Home Assistant. Fish Audio's free model is intended for testing and has no latency guarantee; see the [official model overview](https://docs.fish.audio/overview/capabilities).

API keys are stored in Home Assistant's config entries, outside the integration code directory. Replacing the code during an update does not remove those entries. Empty optional key fields leave existing saved keys in place.

### Local voice (speech recognition and speech without the cloud)

Two on-device engines for Assist pipelines, the same ones that run on XREAL One Pro glasses:

- **Speech recognition:** [tinyasr](https://github.com/dkaraush/tinyasr) Zipformer model `en-ru-uk` (Russian, English, Ukrainian).
- **Speech:** Silero v5.6 Russian voices (`xenia`, `baya`, `kseniya`, `aidar`, `eugene`) through a small C engine. Stress and «ё» are placed automatically.

Audio never leaves the machine. Two static executables for x86_64 and aarch64 ship with the integration; no Python packages are installed. The recognizer includes native FP32 DPDFNet noise reduction and its weights (about 10 MB per architecture), with no separate service or model download for noise reduction. The models (57 MB) are downloaded once into `config/local_voice/` from the `models-v1` release and checked by SHA-256.

The intent model `functiongemma-ha-ru-v5-q8_0.gguf` is downloaded from HuggingFace. If HuggingFace does not answer, the same file is taken from the `models-v2` release on GitHub (upload the plain `.gguf` there under that exact name); both are checked by the same SHA-256. If neither has it, put the file into `config/local_voice/` by hand.

1. Open this integration's **Configure** menu, choose **Local voice**, and turn on **Enable local voice**. Defaults: Russian recognition, accurate mode, voice `xenia`, speed 1, 4 CPU threads.
2. In **Settings → Voice assistants**, open a pipeline and choose **Local Voice** as the speech-to-text engine and as the text-to-speech engine. The conversation agent stays as it is. Voice satellites using that pipeline switch over immediately.

| Setting | Default | |
| --- | --- | --- |
| Recognition language | Russian | Russian, English, Ukrainian, or Automatic (the model picks among the three; more mistakes). Applies regardless of the pipeline language. |
| Recognition mode | Accurate | Accurate weighs 4 hypotheses (beam search), about a quarter slower; Fast keeps one. |
| Voice cleaning | Neural DPDFNet | Removes background noise locally before recognition. Existing installations retain the original spectral filter; select Neural (DPDFNet) in Local voice settings to try it. Quiet-speech gain remains active when noise reduction is off. |
| Voice / speed | xenia / 1.0 | Can also be overridden per pipeline or in `tts.speak`. |
| CPU threads | 4 | |

Speed on an Intel Celeron N5095 (no AVX): 10 s of speech is recognized in 2.4 s (accurate) or 1.9 s (fast); an 8.8 s answer is synthesized in 0.85 s, a short one in 0.16 s. The recognizer keeps its model in memory (about 120 MB); the speech engine maps its model per answer.

Noise reduction is applied to collected phrases, so it does not change satellite wake-word detection or recover audio already clipped at the microphone. Compare the neural and original filters on your recordings: cleaner audio does not guarantee fewer recognition errors, especially for distant speech.

The engines' source is in `native/` (`./native/build.sh` builds both architectures; needs rustup, zig and git, plus build-time NumPy/ONNX for the DPDFNet exporter). Native denoising details and reference tests are in [native/dpdfnet/README.md](native/dpdfnet/README.md). The speech model is converted from the original Silero weights with `tools/export_model.py` (needs PyTorch).

### Local FunctionGemma (intent model on this machine)

A second kind of provider: instead of an API key, the integration starts a bundled `llama-server` (static executable in `bin/<arch>/`, 23 MB) and keeps a fine-tuned **FunctionGemma 270M** model in memory. Nothing leaves the machine and there is no add-on, no published port: the server listens on `127.0.0.1` inside the Home Assistant container.

1. **Settings → Devices & services → Add integration → Universal LLM Assist**, choose **Local FunctionGemma (this server)**. No key and no model list are requested; the entry is created at once.
2. The GGUF model (278 MB, `functiongemma-ha-ru-q8_0.gguf`) is expected in `config/local_voice/`; if its SHA-256 matches, it is used as is. Otherwise the integration looks for a published archive and reports what is missing.
3. In **Settings → Voice assistants** pick this entry as the conversation agent. Speech recognition and speech can come from the same integration (**Local voice** section above).

How a phrase is handled: simple commands — «выключи свет в зале», «весь свет в доме», «яркость 30 в спальне», «громче», «какая температура в зале», «через 10 минут» — are resolved by rules in `fast_path.py` without the model, in microseconds. Everything else goes to FunctionGemma, which answers with `<start_function_call>call:...` and calls one of eight tools: `set_device_state`, `set_brightness`, `set_light_color`, `set_device_value`, `get_device_status`, `media_control`, `run_script`, `activate_scene`.

Measured on an Intel Celeron N5095 (no AVX2): 1.0–1.5 s for a typical command, 3 s for the first one while the prompt cache warms up. The model stays resident, so there is no reload per phrase.

Three levels, conservative by design:

| Level | What it handles | Time |
| --- | --- | --- |
| Rules (`fast_path.py`) | memorized phrases: on/off, whole house, brightness, colour, volume, status, scripts, «через 10 минут» | microseconds |
| Local FunctionGemma | free wording, several devices in one phrase, areas | 1–3 s |
| Cloud agent (optional) | whatever the local model was not sure about | 2–5 s |

In **Configure → Send difficult requests to the cloud** you can pick a cloud entry as the last resort. It is off by default: without it the local agent answers «Не понял команду» and nothing leaves the house. Escalation happens only when the local model returns no call at all or cannot resolve a single device — never when a rule already matched.

### Updates

The integration creates a **Universal LLM Assist** update entity. It checks GitHub releases every six hours. Install a new version from Home Assistant's update panel, or enable **Install new releases automatically** in the model settings to download and install updates as they appear. Installation keeps a backup of the previous component directory and restarts Home Assistant. Existing v0.1.0 manual installations need one manual upgrade to v0.2.2 before this update entity becomes available.

**Ollama Cloud:** Use an [Ollama API key](https://ollama.com/settings/keys), not a local Ollama sign-in. The integration connects directly to `https://ollama.com/v1`. For this API, model names are those returned by the cloud API, for example `gemma4:31b`; CLI names ending in `:cloud` are different.

The default prompt is tuned for spoken responses: short, in the user's language, and based on confirmed tool results. Model latency depends on the provider and selected model. The integration currently uses nonstreaming responses and can call tools for up to eight rounds per request.

## Provider endpoints

| Provider | Default base URL | Model list |
| --- | --- | --- |
| Ollama Cloud | `https://ollama.com/v1` | Ollama `/api/tags` |
| DeepSeek | `https://api.deepseek.com` | `/models` |
| Groq | `https://api.groq.com/openai/v1` | `/models` |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `/models` |
| Local FunctionGemma | `http://127.0.0.1:<free port>` (started by the integration) | fixed model, no catalog |

The model list is loaded only when requested in the setup or options menu. No key is stored in this repository; Home Assistant stores keys in its config entry data.

## Development

The release workflow packages `custom_components/universal_llm_assist` as `universal_llm_assist.zip` when a `v*` tag is pushed. It does not embed API keys.

## License

The integration is **GPL-3.0-or-later**, because the bundled recognizer links tinyasr (GPL-3.0). The speech engine in `native/xrealtts` is MIT. The `en-ru-uk` recognition model is GPL-3.0 (tinyasr), Silero VAD is MIT. The **Silero TTS v5.6** weights are © [Silero](https://github.com/snakers4/silero-models) under **CC BY-NC-SA 4.0** (non-commercial use only); the converted `silero_v56_q8.bin` is distributed under the same terms.

## Поддержать проект

Проект делается в свободное время и бесплатно. Если он сэкономил вам время — можно отблагодарить:

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Спонсорство по желанию: код и релизы остаются открытыми для всех.
