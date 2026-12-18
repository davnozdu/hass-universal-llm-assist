"""Local voice inside Home Assistant (needs pytest-homeassistant-custom-component).

Run from the repository root:
  PYTHONPATH=. LOCAL_VOICE_BIN=... LOCAL_VOICE_MODELS=... pytest -o asyncio_mode=auto tests
"""

import array
import io
import os
from pathlib import Path
from unittest.mock import patch
import wave

import pytest

pytest.importorskip("pytest_homeassistant_custom_component")

# Import the integration before Home Assistant mounts its own testing custom_components.
import custom_components.universal_llm_assist  # noqa: E402,F401

from homeassistant.components import stt, tts  # noqa: E402
from homeassistant.components.tts.helper import get_engine_instance  # noqa: E402
from homeassistant.config_entries import ConfigEntryState  # noqa: E402
from homeassistant.core import HomeAssistant  # noqa: E402
from homeassistant.data_entry_flow import FlowResultType  # noqa: E402
from pytest_homeassistant_custom_component.common import MockConfigEntry  # noqa: E402

DOMAIN = "universal_llm_assist"
BIN = Path(os.environ.get("LOCAL_VOICE_BIN", "/nonexistent"))
MODELS = Path(os.environ.get("LOCAL_VOICE_MODELS", "/nonexistent"))
MODEL_FILES = ("en-ru-uk.tzf", "silero_vad.onnx", "silero_v56_q8.bin")
DATA = {
    "provider": "deepseek",
    "name": "Test",
    "base_url": "https://api.deepseek.com",
    "api_key": "test",
    "model": "deepseek-flash",
}


@pytest.fixture(autouse=True)
async def _enable(hass: HomeAssistant, enable_custom_integrations):
    from homeassistant.setup import async_setup_component

    assert await async_setup_component(hass, "homeassistant", {})
    yield


@pytest.fixture
def engines(hass: HomeAssistant):
    if not all((BIN / b).is_file() for b in ("lvasr", "xrealtts")) or not all(
        (MODELS / m).is_file() for m in MODEL_FILES
    ):
        pytest.skip("host engine builds or models missing")
    target = Path(hass.config.path("local_voice"))
    target.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        if not (target / name).exists():
            (target / name).symlink_to(MODELS / name)

    async def no_download(*_args):
        return None

    with (
        patch("custom_components.universal_llm_assist.local_voice.ensure_models", no_download),
        patch(
            "custom_components.universal_llm_assist.local_voice.binary_path",
            lambda name: BIN / name,
        ),
    ):
        yield


def to_pcm16k(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        s = array.array("h", w.readframes(w.getnframes()))
    return array.array(
        "h", ((s[i] + s[i + 1] + s[i + 2]) // 3 for i in range(0, len(s) - 2, 3))
    ).tobytes()


async def test_local_voice_off_by_default(hass: HomeAssistant):
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get("stt.local_voice") is None
    assert hass.states.get("tts.local_voice") is None


async def test_enable_in_settings_then_speak_and_recognize(hass: HomeAssistant, engines):
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    flow = await hass.config_entries.options.async_init(entry.entry_id)
    assert "local_voice" in flow["menu_options"]
    flow = await hass.config_entries.options.async_configure(
        flow["flow_id"], {"next_step_id": "local_voice"}
    )
    assert flow["type"] is FlowResultType.FORM
    defaults = flow["data_schema"]({})
    assert defaults["local_voice_enabled"] is False
    assert defaults["local_asr_language"] == "ru"
    assert defaults["local_asr_mode"] == "accurate"
    assert defaults["local_listen_cue"] is True
    result = await hass.config_entries.options.async_configure(
        flow["flow_id"], {**defaults, "local_voice_enabled": True}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED

    tts_entity = get_engine_instance(hass, "tts.local_voice")
    stt_entity = stt.async_get_speech_to_text_entity(hass, "stt.local_voice")
    assert tts_entity is not None and stt_entity is not None
    assert tts_entity.async_get_supported_voices("ru")[0].voice_id == "xenia"

    ext, wav = await tts_entity.async_get_tts_audio(
        "Свет на кухне выключен.", "ru", {"voice": "eugene", "speed": "1,1"}
    )
    assert ext == "wav" and wav[:4] == b"RIFF"

    result_stream = tts.async_create_stream(hass, "tts.local_voice", "ru", {"voice": "aidar"})
    result_stream.async_set_message("Готово.")
    assert len(b"".join([c async for c in result_stream.async_stream_result()])) > 1000

    async def audio():
        pcm = to_pcm16k(wav)
        for i in range(0, len(pcm), 4096):
            yield pcm[i : i + 4096]

    meta = stt.SpeechMetadata(
        language="ru",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    assert stt_entity.check_metadata(meta)
    recognized = await stt_entity.async_process_audio_stream(meta, audio())
    assert recognized.result is stt.SpeechResultState.SUCCESS
    assert recognized.text.lower().rstrip(".") == "свет на кухне выключен"

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
