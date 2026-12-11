"""Сброс и проверка выученных команд.

Проверка (`async_review_learned`) — это «посмотреть, что модуль выучил, и починить
ошибки один раз». Ничего волшебного: каждая фраза заново прогоняется тем же путём,
что и живая речь (сначала правила, потом модель). Если свежий ответ отличается от
заученного, правило переписывается свежим ответом и уходит в «на подтверждение»,
чтобы дом не начал слушаться неверной записи. Если сущность из правила исчезла —
правило удаляется. Итог пишется в постоянное уведомление.
"""

from __future__ import annotations

import logging

from homeassistant.core import HomeAssistant

from .const import (
    CONF_LOCAL_MODEL,
    CONF_LOCAL_TIMEOUT,
    CONF_PROVIDER,
    DOMAIN,
    LOCAL_MODEL_NAME,
    LOCAL_PROVIDER,
    LOCAL_TIMEOUT,
)
from .intent_agent import IntentSettings, LocalIntentHandler, entities_of
from .intents import Entity
from .learned import READ_ONLY, actions_key
from .settings import merged_settings

LOGGER = logging.getLogger(__name__)

REVIEW_LIMIT = 40


def _notify(hass: HomeAssistant, message: str, notification_id: str) -> None:
    hass.async_create_task(
        hass.services.async_call(
            "persistent_notification",
            "create",
            {"title": "Universal LLM Assist", "message": message, "notification_id": notification_id},
        )
    )


async def async_reset_learned(hass: HomeAssistant) -> int:
    """Забыть всё выученное."""
    from . import async_get_learned, async_save_learned

    rules = await async_get_learned(hass)
    count = rules.clear()
    await async_save_learned(hass)
    hass.bus.async_fire(f"{DOMAIN}_learned_changed")
    LOGGER.warning("Выученные команды сброшены: %s", count)
    _notify(hass, f"Выученные команды сброшены. Удалено записей: {count}.", "ula_learned_reset")
    return count


def _local_entry(hass: HomeAssistant):
    """Запись интеграции с локальной моделью, если она есть."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        if merged_settings(entry.data, entry.options).get(CONF_PROVIDER) == LOCAL_PROVIDER:
            return entry
    return None


async def _fresh_answer(
    hass: HomeAssistant, phrase: str, entities: list[Entity]
) -> list[tuple[str, dict]] | None:
    """Ответ на фразу «с нуля»: правила, затем локальная модель."""
    entry = _local_entry(hass)
    if entry is None:
        return None
    settings = merged_settings(entry.data, entry.options)
    from . import local_llama

    handler = LocalIntentHandler(
        hass,
        local_llama(hass, entry.entry_id),
        IntentSettings(
            model=str(settings.get(CONF_LOCAL_MODEL, LOCAL_MODEL_NAME)),
            timeout=int(settings.get(CONF_LOCAL_TIMEOUT, LOCAL_TIMEOUT)),
            fast=True,
        ),
    )
    actions = await handler.async_dry_run(phrase, entities)
    return [(item.name, item.arguments) for item in actions] if actions else None


async def async_review_learned(hass: HomeAssistant) -> dict:
    """Один проход по выученному: удалить мусор, починить расхождения."""
    from . import async_get_learned, async_save_learned

    rules = await async_get_learned(hass)
    entities = entities_of(hass)
    known = [item.entity_id for item in entities]

    dropped = rules.drop_invalid(known)

    fixed: list[str] = []
    doubted: list[str] = []
    checked = 0
    for rule in rules.rules():
        if checked >= REVIEW_LIMIT:
            break
        checked += 1
        phrase = rule["phrase"]
        stored = [(item[0], item[1]) for item in rule["actions"]]
        fresh = await _fresh_answer(hass, phrase, entities)
        if not fresh:
            # Модель не уверена: правило не удаляем, но и не применяем.
            if rule["status"] == "active":
                rules.replace(phrase, stored, active=False)
                doubted.append(phrase)
            continue
        if actions_key(fresh) == actions_key(stored):
            continue
        read_only = all(item[0] in READ_ONLY for item in fresh)
        rules.replace(phrase, fresh, active=read_only)
        fixed.append(phrase)

    await async_save_learned(hass)
    hass.bus.async_fire(f"{DOMAIN}_learned_changed")

    total = len(rules.rules())
    LOGGER.warning(
        "Проверка выученного: просмотрено %s, исправлено %s, снято с применения %s, удалено %s, всего %s",
        checked,
        len(fixed),
        len(doubted),
        dropped,
        total,
    )
    lines = [
        f"Просмотрено правил: {checked} из {total}.",
        f"Удалено из-за исчезнувших устройств: {dropped}.",
        f"Исправлено свежим ответом модели: {len(fixed)}.",
        f"Снято с применения (модель больше не уверена): {len(doubted)}.",
    ]
    for phrase in fixed[:10]:
        lines.append(f"• починено: {phrase}")
    for phrase in doubted[:10]:
        lines.append(f"• под вопросом: {phrase}")
    _notify(hass, "\n".join(lines), "ula_learned_review")
    return {"checked": checked, "fixed": fixed, "doubted": doubted, "dropped": dropped}
