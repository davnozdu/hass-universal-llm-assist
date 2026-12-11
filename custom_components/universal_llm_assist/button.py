"""Кнопки управления выученными командами."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .review import async_review_learned, async_reset_learned


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    """Две кнопки: сброс и проверка выученного.

    Одна пара на инстанс: у интеграции может быть несколько записей, а хранилище
    выученного общее — дублировать кнопки незачем.
    """
    state = hass.data.setdefault(DOMAIN, {})
    if state.get("learned_buttons"):
        return
    state["learned_buttons"] = True
    async_add_entities(
        [
            LearnedResetButton(hass, entry),
            LearnedReviewButton(hass, entry),
        ]
    )


class _Base(ButtonEntity):
    _attr_has_entity_name = True
    _attr_should_poll = False

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self._entry = entry
        self._attr_device_info = {"identifiers": {(DOMAIN, entry.entry_id)}, "name": entry.title}
        self._attr_unique_id = f"{self._slug}_{entry.entry_id}"

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(self.hass.bus.async_listen(f"{DOMAIN}_learned_changed", self._changed))

    def _changed(self, _event) -> None:
        self.async_write_ha_state()


class LearnedResetButton(_Base):
    """Сбросить всё, чему модуль научился."""

    _attr_name = "Сбросить выученные команды"
    _attr_icon = "mdi:backspace-outline"
    _slug = "universal_llm_assist_learned_reset"

    async def async_press(self) -> None:
        await async_reset_learned(self.hass)


class LearnedReviewButton(_Base):
    """Прогнать выученное через модель и починить расхождения."""

    _attr_name = "Проверить выученные команды"
    _attr_icon = "mdi:check-decagram-outline"
    _slug = "universal_llm_assist_learned_review"

    async def async_press(self) -> None:
        await async_review_learned(self.hass)
