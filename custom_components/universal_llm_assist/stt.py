"""Local speech-to-text for Assist pipelines (tinyasr, on this machine)."""

import logging
from collections.abc import AsyncIterable

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import local_runtime
from .engine import EngineError
from .local_voice import LocalVoiceRuntime
from .local_voice_const import ASR_LANGUAGES, CONF_DENOISE

LOGGER = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 16000 * 2 * 120  # two minutes, the recognizer's limit


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add local recognition only when it is enabled in the settings."""
    if runtime := local_runtime(hass, entry):
        async_add_entities([LocalVoiceSTT(entry, runtime)])


class LocalVoiceSTT(SpeechToTextEntity):
    """Recognize speech on this machine, in the language chosen in the settings."""

    _attr_name = "Local Voice"

    def __init__(self, entry: ConfigEntry, runtime: LocalVoiceRuntime) -> None:
        self._attr_unique_id = f"{entry.entry_id}_local_stt"
        self._runtime = runtime

    @property
    def supported_languages(self) -> list[str]:
        return list(ASR_LANGUAGES)

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Collect the phrase, then recognize it."""
        chunks: list[bytes] = []
        size = 0
        async for chunk in stream:
            if size + len(chunk) > MAX_AUDIO_BYTES:
                chunk = chunk[: MAX_AUDIO_BYTES - size]
            chunks.append(chunk)
            size += len(chunk)
            if size >= MAX_AUDIO_BYTES:
                break
        pcm = b"".join(chunks)
        # A WAV file (HTTP API) or raw PCM (Assist pipeline).
        if pcm[:4] == b"RIFF" and (pos := pcm.find(b"data", 12)) != -1:
            pcm = pcm[pos + 8 :]
        # Native DPDFNet and gain run in the existing recognizer process.
        # Only the legacy spectral mode uses numpy/scipy in a worker thread.
        from .audio_clean import clean_pcm, save_last_wav

        raw = pcm
        if self._runtime.native_cleaning is None:
            denoise = bool(self._runtime.settings.get(CONF_DENOISE, True))
            pcm = await self.hass.async_add_executor_job(clean_pcm, pcm, 16000, denoise)
        if LOGGER.isEnabledFor(logging.DEBUG):
            # Живая запись последней фразы: по ней видно, где шум, а где речь.
            await self.hass.async_add_executor_job(
                save_last_wav, raw, self.hass.config.path("local_voice", "last_stt_raw.wav")
            )
        try:
            text = await self._runtime.recognize(pcm)
        except EngineError as err:
            LOGGER.error("Local speech recognition failed: %s", err)
            return SpeechResult(None, SpeechResultState.ERROR)
        return SpeechResult(text, SpeechResultState.SUCCESS)
