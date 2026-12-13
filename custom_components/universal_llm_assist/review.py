"""Сброс и проверка выученных команд.

Проверка (`async_review_learned`) — это «посмотреть, что модуль выучил, и починить
ошибки один раз». Ничего волшебного: каждая фраза заново прогоняется тем же путём,
что и живая речь (сначала правила, потом модель). Если свежий ответ отличается от
заученного, правило переписывается свежим ответом и уходит в «на подтверждение»,
чтобы дом не начал слушаться неверной записи. Если сущность из правила исчезла —
правило удаляется. Итог пишется в постоянное уведомление.
"""

from __future__ import annotations

import asyncio
import json
import logging

from homeassistant.core import HomeAssistant

from homeassistant.const import CONF_API_KEY

from .const import (
    CONF_AREA_ALIASES,
    CONF_BASE_URL,
    CONF_LOCAL_MODEL,
    CONF_LOCAL_FAST,
    CONF_LOCAL_MODEL_ENABLED,
    CONF_MODEL,
    CONF_LOCAL_TIMEOUT,
    CONF_PROVIDER,
    DOMAIN,
    LOCAL_MODEL_NAME,
    LOCAL_PROVIDER,
    LOCAL_TIMEOUT,
)
from .conversation import area_alias_map
from .fast_path import parse_area_aliases
from .intent_agent import IntentSettings, LocalIntentHandler, entities_of
from .intents import Entity
from .learned import READ_ONLY, THRESHOLD, actions_key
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


def _drop_dead_entities(hass: HomeAssistant) -> list[str]:
    """Убрать из реестра свои же сущности, которых больше нет.

    Прошлые сборки оставляли после себя кнопки вида «…_2»: записи в реестре живы,
    сущностей за ними нет. Трогаем только свою платформу и только то, что не
    отключено вручную, — чужие записи не наше дело.
    """
    from homeassistant.helpers import entity_registry as er

    registry = er.async_get(hass)
    dead: list[str] = []
    for entry in list(registry.entities.values()):
        if entry.platform != DOMAIN or entry.disabled_by is not None:
            continue
        if entry.entity_id in hass.states.async_entity_ids():
            continue
        dead.append(entry.entity_id)
        registry.async_remove(entry.entity_id)
    return dead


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


def _cloud_entry(hass: HomeAssistant):
    """Запись с облачным провайдером и ключом — запасной вариант проверки."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        settings = merged_settings(entry.data, entry.options)
        if settings.get(CONF_PROVIDER) == LOCAL_PROVIDER:
            continue
        if settings.get(CONF_API_KEY):
            return entry
    return None


async def _fresh_answer(
    hass: HomeAssistant, phrase: str, entities: list[Entity]
) -> list[tuple[str, dict]] | None:
    """Ответ на фразу «с нуля»: правила, затем модель (локальная, иначе облачная)."""
    entry = _local_entry(hass)
    if entry is None:
        return await _cloud_answer(hass, phrase, entities)
    settings = merged_settings(entry.data, entry.options)
    from . import local_llama

    handler = LocalIntentHandler(
        hass,
        local_llama(hass, entry.entry_id),
        IntentSettings(
            model=str(settings.get(CONF_LOCAL_MODEL, LOCAL_MODEL_NAME)),
            timeout=int(settings.get(CONF_LOCAL_TIMEOUT, LOCAL_TIMEOUT)),
            fast=bool(settings.get(CONF_LOCAL_FAST, True)),
            model_enabled=bool(settings.get(CONF_LOCAL_MODEL_ENABLED, True)),
            area_aliases={
                **area_alias_map(hass),
                **parse_area_aliases(settings.get(CONF_AREA_ALIASES, "")),
            },
        ),
    )
    actions = await handler.async_dry_run(phrase, entities)
    if actions:
        return [(item.name, item.arguments) for item in actions]
    return await _cloud_answer(hass, phrase, entities)


async def _cloud_answer(
    hass: HomeAssistant, phrase: str, entities: list[Entity]
) -> list[tuple[str, dict]] | None:
    """Та же фраза, но через облако. Нет ключа или сети — молча пропускаем."""
    entry = _cloud_entry(hass)
    if entry is None:
        return None
    settings = merged_settings(entry.data, entry.options)
    from .client import request_completion
    from .intents import parse_calls, system_prompt

    try:
        message = await request_completion(
            hass,
            settings[CONF_PROVIDER],
            settings[CONF_BASE_URL],
            settings[CONF_API_KEY],
            settings[CONF_MODEL],
            [
                {"role": "system", "content": system_prompt(entities)},
                {"role": "user", "content": phrase},
            ],
            None,
            temperature=0.0,
            max_tokens=256,
        )
    except Exception as err:  # noqa: BLE001 - нет сети или ключа: просто не проверяем
        LOGGER.debug("облачная проверка недоступна: %s", err)
        return None
    message = message.get("choices", [{}])[0].get("message", {}) if message else {}
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in message.get("tool_calls") or []
        if call.get("function")
    ]
    if not calls:
        calls = [(item.name, item.arguments) for item in parse_calls(str(message.get("content") or ""))]
    return calls or None


async def async_review_learned(hass: HomeAssistant) -> dict:
    """Один проход по выученному: удалить мусор, починить расхождения.

    Строго в один поток: фразы идут по одной, второй проход поверх первого не
    запускается. Модель одна, параллельные запросы только мешают ей и греют CPU.
    """
    from . import async_get_learned, async_save_learned

    state = hass.data.setdefault(DOMAIN, {})
    lock = state.setdefault("learned_review_lock", asyncio.Lock())
    if lock.locked():
        LOGGER.warning("Проверка выученного уже идёт — второй проход пропускаю")
        return {"skipped": "already running"}
    async with lock:
        return await _async_review_locked(hass)


async def _async_review_locked(hass: HomeAssistant) -> dict:
    from . import async_get_learned, async_save_learned

    rules = await async_get_learned(hass)
    if not rules.rules():
        LOGGER.debug("проверка выученного: список пуст")
        duplicates = rules.drop_duplicates()
        dead = _drop_dead_entities(hass)
        if duplicates or dead:
            await async_save_learned(hass)
        return {"checked": 0, "fixed": [], "doubted": [], "dropped": 0,
                "duplicates": duplicates, "dead_entities": dead}
    if _local_entry(hass) is None and _cloud_entry(hass) is None:
        LOGGER.debug("проверка выученного: нет ни локальной, ни облачной модели — пропускаю")
        return {"skipped": "no model"}
    # Полный дом, без фильтра голоса: правило обязано найти свою сущность, даже если
    # голосом её больше не показываем — иначе проверка удалит живую команду.
    entities = entities_of(hass, filtered=False)
    known = [item.entity_id for item in entities]

    dropped = rules.drop_invalid(known)
    duplicates = rules.drop_duplicates()
    dead = _drop_dead_entities(hass)

    fixed: list[str] = []
    doubted: list[str] = []
    checked = 0
    for rule in rules.rules():
        if checked >= REVIEW_LIMIT:
            break
        checked += 1
        phrase = rule["phrase"]
        stored = [(item[0], item[1]) for item in rule["actions"]]
        previous = rule.copy()
        fresh = await _fresh_answer(hass, phrase, entities)
        if rule != previous or rule not in rules.rules():
            continue
        if not fresh:
            # Правило, трижды подтверждённое человеком, не снимаем только из-за неуверенности модели.
            if rule["status"] == "active" and int(rule.get("explicit") or 0) < THRESHOLD:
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
        "Проверка выученного: просмотрено %s, исправлено %s, снято с применения %s, "
        "удалено %s, дублей %s, мёртвых записей %s, всего %s",
        checked,
        len(fixed),
        len(doubted),
        dropped,
        duplicates,
        len(dead),
        total,
    )
    lines = [
        f"Просмотрено правил: {checked} из {total}.",
        f"Удалено из-за исчезнувших устройств: {dropped}.",
        f"Исправлено свежим ответом модели: {len(fixed)}.",
        f"Снято с применения (модель больше не уверена): {len(doubted)}.",
        f"Убрано дублей: {duplicates}.",
        f"Убрано мёртвых записей реестра: {len(dead)}.",
    ]
    for phrase in fixed[:10]:
        lines.append(f"• починено: {phrase}")
    for phrase in doubted[:10]:
        lines.append(f"• под вопросом: {phrase}")
    _notify(hass, "\n".join(lines), "ula_learned_review")
    return {
        "checked": checked,
        "fixed": fixed,
        "doubted": doubted,
        "dropped": dropped,
        "duplicates": duplicates,
        "dead_entities": dead,
    }
