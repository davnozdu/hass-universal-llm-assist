"""Local speech recognition and synthesis: model download, engine lifecycle, settings form."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import voluptuous as vol

from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from .engine import AsrServer, EngineError, binary_path, synthesize
from .local_voice_const import (
    CONF_DENOISE,
    CONF_DENOISE_MODE,
    DENOISE_DPDFNET,
    DENOISE_SPECTRAL,
    ASR_AUTO,
    ASR_BEAM,
    ASR_LANGUAGES,
    ASR_MODE_ACCURATE,
    ASR_MODE_FAST,
    CONF_ASR_LANGUAGE,
    CONF_ASR_MODE,
    CONF_LISTEN_CUE,
    CONF_LOCAL_ENABLED,
    CONF_SPEED,
    CONF_THREADS,
    CONF_VOICE,
    DEFAULTS,
    MODEL_ASR,
    MODEL_TTS,
    MODEL_VAD,
    MODELS,
    MODELS_DIR,
    VOICES,
)
from .models import ModelError, ensure_models

LOGGER = logging.getLogger(__name__)


def local_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Local voice values from merged entry settings, with defaults."""
    result = {key: settings.get(key, default) for key, default in DEFAULTS.items()}
    # Existing installations keep their filter until the user chooses the new
    # mode. Fresh configurations start with the bundled neural denoiser.
    if CONF_DENOISE_MODE not in settings and (
        CONF_DENOISE in settings or settings.get(CONF_LOCAL_ENABLED, False)
    ):
        result[CONF_DENOISE_MODE] = DENOISE_SPECTRAL
    return result


def recognition_languages(setting: str) -> str:
    """The language list passed to the recognizer for a settings value."""
    return ",".join(ASR_LANGUAGES) if setting == ASR_AUTO else setting


def parse_speed(value: Any, default: float) -> float:
    """Speech speed: accepts 1.2 and "1,2", clamps to 0.5-2."""
    try:
        speed = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return default
    return min(2.0, max(0.5, speed))


class LocalVoiceRuntime:
    """Downloads the models and runs the recognizer on first use (or at warm-up)."""

    def __init__(self, hass: HomeAssistant, settings: dict[str, Any]) -> None:
        self.hass = hass
        self.settings = local_settings(settings)
        self.directory = Path(hass.config.path(MODELS_DIR))
        self._lock = asyncio.Lock()
        self._asr: AsrServer | None = None
        self._tts_binary: Path | None = None
        self._stopped = False

    @property
    def native_cleaning(self) -> str | None:
        """None keeps the legacy Python filter; other modes run inside lvasr."""
        if not self.settings[CONF_DENOISE]:
            return "gain"
        if self.settings[CONF_DENOISE_MODE] == DENOISE_DPDFNET:
            return "dpdfnet"
        return None

    async def async_ready(self) -> None:
        """Make sure models are present and the recognizer is running."""
        async with self._lock:
            if self._stopped:
                raise EngineError("Local voice is stopped")
            if self._asr is not None:
                return
            try:
                await ensure_models(
                    self.hass, async_get_clientsession(self.hass), self.directory, MODELS
                )
                asr_bin = await self.hass.async_add_executor_job(binary_path, "lvasr")
                tts_bin = await self.hass.async_add_executor_job(binary_path, "xrealtts")
            except ModelError as err:
                raise EngineError(str(err)) from err
            asr = AsrServer(
                asr_bin,
                self.directory / MODEL_ASR.name,
                self.directory / MODEL_VAD.name,
                int(self.settings[CONF_THREADS]),
                clean=self.native_cleaning,
            )
            try:
                await asr.start()
            except OSError as err:
                raise EngineError(f"Speech recognition did not start: {err}") from err
            self._asr, self._tts_binary = asr, tts_bin

    async def async_warm_up(self) -> None:
        """Prepare in the background so the first phrase is not delayed."""
        try:
            await self.async_ready()
        except EngineError as err:
            LOGGER.error("Local voice is not ready: %s", err)
        else:
            LOGGER.info("Local voice ready")

    async def async_stop(self) -> None:
        async with self._lock:
            self._stopped = True
            if self._asr is not None:
                await self._asr.stop()
                self._asr = None

    async def recognize(self, pcm: bytes) -> str:
        await self.async_ready()
        assert self._asr is not None
        return await self._asr.recognize(
            pcm,
            recognition_languages(self.settings[CONF_ASR_LANGUAGE]),
            ASR_BEAM.get(self.settings[CONF_ASR_MODE], 4),
        )

    async def speak(self, text: str, voice: str | None, speed: Any) -> bytes:
        await self.async_ready()
        assert self._tts_binary is not None
        if voice not in VOICES:
            voice = self.settings[CONF_VOICE]
        default_speed = float(self.settings[CONF_SPEED])
        return await synthesize(
            self._tts_binary,
            self.directory / MODEL_TTS.name,
            text,
            voice,
            parse_speed(default_speed if speed is None else speed, default_speed),
            int(self.settings[CONF_THREADS]),
        )


def local_voice_schema(current: dict[str, Any]) -> vol.Schema:
    """Options form for the local engines."""
    values = local_settings(current)
    return vol.Schema(
        {
            vol.Required(CONF_LOCAL_ENABLED, default=values[CONF_LOCAL_ENABLED]): BooleanSelector(),
            vol.Required(CONF_ASR_LANGUAGE, default=values[CONF_ASR_LANGUAGE]): SelectSelector(
                SelectSelectorConfig(
                    options=[*ASR_LANGUAGES, ASR_AUTO],
                    translation_key="local_asr_language",
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(CONF_DENOISE, default=values[CONF_DENOISE]): BooleanSelector(),
            vol.Required(CONF_DENOISE_MODE, default=values[CONF_DENOISE_MODE]): SelectSelector(
                SelectSelectorConfig(
                    options=[DENOISE_DPDFNET, DENOISE_SPECTRAL],
                    translation_key="local_denoise_mode",
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(CONF_ASR_MODE, default=values[CONF_ASR_MODE]): SelectSelector(
                SelectSelectorConfig(
                    options=[ASR_MODE_ACCURATE, ASR_MODE_FAST],
                    translation_key="local_asr_mode",
                    mode=SelectSelectorMode.LIST,
                )
            ),
            vol.Required(CONF_VOICE, default=values[CONF_VOICE]): SelectSelector(
                SelectSelectorConfig(
                    options=[SelectOptionDict(value=k, label=v) for k, v in VOICES.items()],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(CONF_SPEED, default=values[CONF_SPEED]): NumberSelector(
                NumberSelectorConfig(min=0.5, max=2.0, step=0.05, mode=NumberSelectorMode.SLIDER)
            ),
            vol.Required(CONF_THREADS, default=values[CONF_THREADS]): NumberSelector(
                NumberSelectorConfig(min=1, max=8, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required(CONF_LISTEN_CUE, default=values[CONF_LISTEN_CUE]): BooleanSelector(),
        }
    )


def clean_local_input(user_input: dict[str, Any]) -> dict[str, Any]:
    """Form values with the right types."""
    return {
        CONF_LOCAL_ENABLED: bool(user_input[CONF_LOCAL_ENABLED]),
        CONF_ASR_LANGUAGE: user_input[CONF_ASR_LANGUAGE],
        CONF_ASR_MODE: user_input[CONF_ASR_MODE],
        CONF_DENOISE: bool(user_input[CONF_DENOISE]),
        CONF_DENOISE_MODE: user_input.get(CONF_DENOISE_MODE, DENOISE_SPECTRAL),
        CONF_VOICE: user_input[CONF_VOICE],
        CONF_SPEED: round(float(user_input[CONF_SPEED]), 2),
        CONF_THREADS: int(user_input[CONF_THREADS]),
        CONF_LISTEN_CUE: bool(user_input.get(CONF_LISTEN_CUE, True)),
    }
