"""Set up Universal LLM Assist."""

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

from .const import DOMAIN
from .local_voice import LocalVoiceRuntime
from .local_voice_const import CONF_LOCAL_ENABLED
from .preview import FishPreviewView
from .settings import merged_settings

PLATFORMS = [Platform.CONVERSATION, Platform.STT, Platform.TTS, Platform.UPDATE]


def local_runtime(hass: HomeAssistant, entry: ConfigEntry) -> LocalVoiceRuntime | None:
    """The entry's local speech engines, if enabled."""
    return hass.data.get(DOMAIN, {}).get("local", {}).get(entry.entry_id)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up the conversation agent."""
    state = hass.data.setdefault(DOMAIN, {})
    if not state.get("preview_view_registered"):
        hass.http.register_view(FishPreviewView(hass))
        state["preview_view_registered"] = True
    settings = merged_settings(entry.data, entry.options)
    if settings.get(CONF_LOCAL_ENABLED):
        runtime = LocalVoiceRuntime(hass, settings)
        state.setdefault("local", {})[entry.entry_id] = runtime
        # Models (first time) and the recognizer load in the background; the agent is ready at once.
        entry.async_create_background_task(
            hass, runtime.async_warm_up(), f"{DOMAIN} local voice warm-up"
        )
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(async_update_options))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload the conversation agent."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded and (
        runtime := hass.data.get(DOMAIN, {}).get("local", {}).pop(entry.entry_id, None)
    ):
        await runtime.async_stop()
    return unloaded


async def async_update_options(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Apply updated provider settings."""
    await hass.config_entries.async_reload(entry.entry_id)
