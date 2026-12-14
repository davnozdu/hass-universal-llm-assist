"""Set up Universal LLM Assist."""

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, Platform
import voluptuous as vol

from homeassistant.core import CoreState, HomeAssistant, HomeAssistantError, ServiceCall, callback
from homeassistant.helpers.storage import Store

import asyncio
from copy import deepcopy
import logging
from pathlib import Path
from typing import Any

from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
    CONF_LEARNED_REVIEW,
    CONF_LOCAL_FILTER,
    CONF_LOCAL_GPU,
    CONF_LOCAL_MODEL,
    CONF_LOCAL_MODEL_ENABLED,
    CONF_LOCAL_TIMEOUT,
    CONF_PROVIDER,
    DOMAIN,
    LOCAL_GPU_LAYERS,
    LOCAL_PROVIDER,
)
from .engine import EngineError, binary_path, optional_binary, vulkan_env
from .learned import LearnedRules
from .llama import LlamaError, LlamaServer
from .local_voice import LocalVoiceRuntime
from .local_voice_const import (
    CONF_LOCAL_ENABLED,
    CONF_THREADS,
    DEFAULTS,
    INTENT_BINARY,
    INTENT_BINARY_VULKAN,
    INTENT_MODELS,
    MODELS_DIR,
)
from .models import ModelError, ensure_models
from .preview import FishPreviewView
from .settings import merged_settings

LOGGER = logging.getLogger(__name__)

LEARNED_STORE = f"{DOMAIN}.learned"


async def async_get_learned(hass: HomeAssistant) -> LearnedRules:
    """Выученные фразы: грузятся один раз и живут в hass.data."""
    state = hass.data.setdefault(DOMAIN, {})
    rules = state.get("learned")
    if rules is not None:
        return rules
    async with state.setdefault("learned_lock", asyncio.Lock()):
        if "learned" not in state:
            store = Store(hass, 1, LEARNED_STORE)
            saved = await store.async_load() or {}
            rules = LearnedRules(saved.get("rules") if isinstance(saved, dict) else None)
            rules.store = store
            state["learned"] = rules
        return state["learned"]


async def async_save_learned(hass: HomeAssistant) -> None:
    state = hass.data.get(DOMAIN, {})
    async with state.setdefault("learned_lock", asyncio.Lock()):
        rules = state.get("learned")
        while rules is not None and rules.dirty:
            snapshot = deepcopy(rules.as_dict())
            rules.dirty = False
            try:
                await rules.store.async_save({"rules": snapshot})
            except (Exception, asyncio.CancelledError):
                rules.dirty = True
                raise


async def _async_learned_service(call) -> dict:
    """Сервис подтверждения выученных команд."""
    hass = call.hass
    rules = await async_get_learned(hass)
    action = call.data["action"]
    phrase = call.data.get("phrase", "")
    if action == "list":
        return {"rules": rules.rules()}
    if action == "search":
        query = call.data.get("query", "")
        status = call.data.get("status") or None
        return {"rules": rules.search(query, status), "query": query}
    if action == "reset":
        from .review import async_reset_learned

        count = await async_reset_learned(hass)
        return {"removed": count, "rules": rules.rules()}
    if action == "review":
        from .review import async_review_learned

        return await async_review_learned(hass)
    if action == "dedupe":
        merged = rules.drop_duplicates()
        await async_save_learned(hass)
        return {"merged": merged, "rules": rules.rules()}
    if action == "targets":
        from .intent_agent import entities_of

        entities = entities_of(hass, filtered=False)
        return {
            "targets": [
                {
                    "entity_id": item.entity_id,
                    "name": item.name,
                    "domain": item.domain,
                    "area": item.area or "",
                }
                for item in entities
                if item.domain != "sensor"
            ]
        }
    if action == "save":
        entity_id = str(call.data.get("entity_id") or "").strip()
        service = str(call.data.get("service") or "").strip()
        old_phrase = str(call.data.get("old_phrase") or "").strip() or None
        raw_actions = call.data.get("actions")
        if raw_actions:
            actions = [(str(item[0]), dict(item[1])) for item in raw_actions]
        else:
            if not entity_id or "." not in entity_id:
                raise HomeAssistantError("Выберите скрипт или устройство")
            if hass.states.get(entity_id) is None:
                raise HomeAssistantError(f"Сущность не найдена: {entity_id}")
            domain = entity_id.split(".", 1)[0]
            if domain == "script":
                actions = [("run_script", {"script_id": entity_id})]
            elif domain == "scene":
                actions = [("activate_scene", {"scene_id": entity_id})]
            elif domain == "button":
                actions = [("set_device_state", {"entity_id": entity_id, "service": "press"})]
            elif domain == "vacuum":
                actions = [("set_device_state", {"entity_id": entity_id, "service": service or "start"})]
            elif domain == "cover":
                actions = [("set_device_state", {"entity_id": entity_id, "service": service or "open"})]
            elif domain == "media_player" and service in ("play_pause", "volume_up", "volume_down", "next", "prev"):
                actions = [("media_control", {"entity_id": entity_id, "action": service})]
            else:
                actions = [("set_device_state", {"entity_id": entity_id, "service": service or "turn_on"})]
        try:
            rules.upsert(phrase, actions, old_phrase=old_phrase, active=True)
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        await async_save_learned(hass)
        return {"rules": rules.rules()}
    if action == "approve":
        if not rules.approve(phrase):
            raise HomeAssistantError(f"Не нашёл выученную фразу: {phrase}")
    elif action == "forget":
        if not rules.forget(phrase):
            raise HomeAssistantError(f"Не нашёл выученную фразу: {phrase}")
    await async_save_learned(hass)
    return {"rules": rules.rules()}

PLATFORMS = [
    Platform.BUTTON,
    Platform.CONVERSATION,
    Platform.STT,
    Platform.TTS,
    Platform.UPDATE,
]


def local_runtime(hass: HomeAssistant, entry: ConfigEntry) -> LocalVoiceRuntime | None:
    """The entry's local speech engines, if enabled."""
    return hass.data.get(DOMAIN, {}).get("local", {}).get(entry.entry_id)


def local_llama(hass: HomeAssistant, entry_id: str) -> LlamaServer | None:
    """The entry's local intent model server, if it is running."""
    return hass.data.get(DOMAIN, {}).get("llama", {}).get(entry_id)


async def async_start_llama(
    hass: HomeAssistant, entry: ConfigEntry, settings: dict
) -> LlamaServer | None:
    """Download the model if needed and start llama-server next to Home Assistant."""
    directory = Path(hass.config.path(MODELS_DIR))
    try:
        await ensure_models(
            hass, async_get_clientsession(hass), directory, INTENT_MODELS
        )
        binary = await hass.async_add_executor_job(binary_path, INTENT_BINARY)
    except (ModelError, EngineError) as err:
        LOGGER.error("Local intent model is not available: %s", err)
        return None
    threads = int(settings.get(CONF_THREADS, DEFAULTS[CONF_THREADS]))
    gpu_layers = int(settings.get(CONF_LOCAL_GPU, LOCAL_GPU_LAYERS) or 0)
    extra_env: dict[str, str] = {}
    if gpu_layers > 0:
        # Второй движок: тот же сервер, собранный с Vulkan. Один бинарь умеет оба
        # режима — сколько слоёв отдать видеокарте, решает -ngl.
        vulkan = optional_binary(INTENT_BINARY_VULKAN)
        if vulkan is not None:
            binary = vulkan
            extra_env = vulkan_env()
            LOGGER.warning(
                "Локальная модель: Vulkan-сборка, слоёв на видеокарту %s%s",
                gpu_layers,
                "" if extra_env else " (драйвер Mesa не найден — будет процессор)",
            )
        else:
            LOGGER.warning(
                "Слои для GPU заданы (%s), но сборки %s нет — работаю процессором",
                gpu_layers,
                INTENT_BINARY_VULKAN,
            )
    server = LlamaServer(
        binary,
        directory / INTENT_MODELS[0].name,
        threads=threads,
        gpu_layers=gpu_layers if extra_env else 0,
        extra_env=extra_env,
    )
    try:
        await server.start()
    except LlamaError as err:
        LOGGER.error("Local intent model did not start: %s", err)
        return None
    LOGGER.warning("Local intent model is ready on %s", server.url)
    return server


async def _async_prepare_selector(
    hass: HomeAssistant, filtered: bool = True, area_aliases_raw: str = ""
) -> None:
    """Обучить модель выбора устройства на устройствах этого дома (если нужно)."""
    from .conversation import area_alias_map
    from .fast_path import parse_area_aliases
    from .intent_agent import entities_of
    from .selector import default_path, house_hash, reset, save, selector, train, use
    from .synthetic import build

    if hass.state is not CoreState.running:
        # Реестр состояний заполняется после старта: иначе модель обучится на пустом доме.
        async def _later(_event: Any) -> None:
            await _async_prepare_selector(hass, filtered, area_aliases_raw)

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _later)
        return

    entities = entities_of(hass, filtered)
    if len(entities) < 3:
        return
    try:
        from_registry = area_alias_map(hass)
    except (TypeError, KeyError, AttributeError):
        from_registry = {}
    area_aliases = {**from_registry, **parse_area_aliases(area_aliases_raw)}
    house = house_hash(entities, area_aliases)
    known = {entity.entity_id for entity in entities}
    path = default_path(hass.config.path())

    def _prepare() -> None:
        use(path, known)
        model = selector()
        if model:
            # Своя модель (например, обученная на большом корпусе) остаётся. Свою же
            # автосборку обновляем при смене состава, имён или комнат.
            if model.kind != "centroid" or model.house == house:
                LOGGER.debug("модель выбора устройства: %s устройств", model.devices)
                return
        pairs = build(entities, area_aliases=area_aliases)
        if not pairs:
            return
        save({**train(pairs), "devices": len(entities)}, path, house)
        reset()
        use(path, known)
        LOGGER.warning(
            "Модель выбора устройства обучена на этом доме: %s фраз, %s устройств",
            len(pairs),
            len(entities),
        )

    await hass.async_add_executor_job(_prepare)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up the conversation agent."""
    state = hass.data.setdefault(DOMAIN, {})
    if not state.get("preview_view_registered"):
        hass.http.register_view(FishPreviewView(hass))
        state["preview_view_registered"] = True
    await async_get_learned(hass)
    if merged_settings(entry.data, entry.options).get(CONF_PROVIDER) == LOCAL_PROVIDER:
        _schedule_learned_review(hass, entry)
    if not state.get("learned_panel"):
        from .panel import LearnedPanelView, async_register_panel

        if not state.get("learned_panel_view"):
            hass.http.register_view(LearnedPanelView(hass))
            state["learned_panel_view"] = True
        state["learned_panel"] = await async_register_panel(hass)
    if not state.get("learned_service"):
        hass.services.async_register(
            DOMAIN,
            "learned",
            _async_learned_service,
            schema=vol.Schema(
                {
                    vol.Required("action"): vol.In(
                        ["list", "search", "approve", "forget", "reset", "review", "dedupe", "save", "targets"]
                    ),
                    vol.Optional("phrase", default=""): str,
                    vol.Optional("old_phrase", default=""): str,
                    vol.Optional("entity_id", default=""): str,
                    vol.Optional("service", default=""): str,
                    vol.Optional("actions"): list,
                    vol.Optional("query", default=""): str,
                    vol.Optional("status"): vol.In(["watching", "pending", "active", "broken"]),
                }
            ),
            supports_response=True,
        )
        state["learned_service"] = True
    settings = merged_settings(entry.data, entry.options)
    # Второй этап выключен — не поднимаем llama-server вовсе: ни процессора, ни памяти.
    if settings.get(CONF_PROVIDER) == LOCAL_PROVIDER and settings.get(
        CONF_LOCAL_MODEL_ENABLED, True
    ):
        state.setdefault("llama", {})
        entry.async_create_background_task(
            hass,
            _async_prepare_llama(hass, entry, settings),
            f"{DOMAIN} local intent warm-up",
        )
    if settings.get(CONF_PROVIDER) == LOCAL_PROVIDER:
        # Модель выбора устройства тренируется на этом доме и лежит в .storage:
        # чужих весов в поставке нет. Чтение и обучение — в фоновом потоке.
        from .const import CONF_AREA_ALIASES

        entry.async_create_background_task(
            hass,
            _async_prepare_selector(
                hass,
                bool(settings.get(CONF_LOCAL_FILTER, True)),
                str(settings.get(CONF_AREA_ALIASES, "") or ""),
            ),
            f"{DOMAIN} selector",
        )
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


def _schedule_learned_review(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Проверка выученного по расписанию: сутки, неделя, месяц или никогда."""
    settings = merged_settings(entry.data, entry.options)
    choice = settings.get(CONF_LEARNED_REVIEW, "weekly")
    hours = {"daily": 24, "weekly": 168, "monthly": 720}.get(str(choice))
    state = hass.data.setdefault(DOMAIN, {})
    if not hours or state.get("learned_review_scheduled"):
        return

    from datetime import timedelta

    from homeassistant.helpers.event import async_track_time_interval

    async def _run(_now) -> None:
        from .review import async_review_learned

        await async_review_learned(hass)

    @callback
    def _start(_event=None) -> None:
        entry.async_on_unload(
            async_track_time_interval(hass, _run, timedelta(hours=hours))
        )
        state["learned_review_scheduled"] = True
        entry.async_on_unload(lambda: state.pop("learned_review_scheduled", None))
        LOGGER.warning("Проверка выученных команд включена: каждые %s ч", hours)

    if hass.is_running:
        _start()
    else:
        from homeassistant.const import EVENT_HOMEASSISTANT_STARTED

        entry.async_on_unload(hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _start))


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload the conversation agent."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded and (
        runtime := hass.data.get(DOMAIN, {}).get("local", {}).pop(entry.entry_id, None)
    ):
        await runtime.async_stop()
    if unloaded and (
        server := hass.data.get(DOMAIN, {}).get("llama", {}).pop(entry.entry_id, None)
    ):
        await server.stop()
    return unloaded


async def _async_prepare_llama(
    hass: HomeAssistant, entry: ConfigEntry, settings: dict
) -> None:
    """Keep the model off the startup path: the agent answers as soon as it is up."""
    server = await async_start_llama(hass, entry, settings)
    if server is None:
        return
    hass.data.setdefault(DOMAIN, {}).setdefault("llama", {})[entry.entry_id] = server
    # Прогрев ждёт окончания старта: в момент setup половина устройств ещё не в состояниях.
    await _async_wait_started(hass)
    await _async_prime_model(hass, server, settings)


async def _async_wait_started(hass: HomeAssistant) -> None:
    """Ждать homeassistant_started, но не дольше пяти минут."""
    if hass.is_running:
        return
    import asyncio

    from homeassistant.const import EVENT_HOMEASSISTANT_STARTED

    done = asyncio.Event()
    fired = False

    @callback
    def _started(_event) -> None:
        nonlocal fired
        fired = True
        done.set()

    remove = hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _started)
    try:
        await asyncio.wait_for(done.wait(), timeout=300)
    except TimeoutError:
        LOGGER.warning("Home Assistant did not finish starting; priming the model anyway")
    finally:
        if not fired:
            remove()


async def _async_prime_model(
    hass: HomeAssistant, server: LlamaServer, settings: dict
) -> None:
    """One throwaway request so the system prompt is already in the model's cache.

    Parsing the device list costs tens of seconds on a weak CPU; doing it at startup
    means the first real phrase is answered as fast as the rest.
    """
    from .intent_agent import IntentSettings, LocalModelClient, entities_of  # local import: no cycles

    client = LocalModelClient(
        hass,
        IntentSettings(
            model=str(settings.get(CONF_LOCAL_MODEL, "functiongemma-ha-ru-q8_0.gguf")),
            timeout=180,  # первый разбор промпта на слабом CPU идёт десятки секунд
            fast=True,
        ),
    )
    try:
        rules = await async_get_learned(hass)
        entities = entities_of(hass, bool(settings.get(CONF_LOCAL_FILTER, True)), rules.entity_ids())
        # Тот же промпт, что у живой фразы: инструменты, зоны и постоянные приборы
        # (сценарии, сцены, пылесос, погода) попадают в кэш сервера, и первая фраза
        # после старта отвечает так же быстро, как остальные.
        from .const import CONF_AREA_ALIASES
        from .conversation import area_alias_map
        from .fast_path import parse_area_aliases
        from .intent_agent import LocalIntentHandler

        aliases = {
            **area_alias_map(hass),
            **parse_area_aliases(str(settings.get(CONF_AREA_ALIASES, "") or "")),
        }
        prompt, _ = LocalIntentHandler.model_system("включи свет", entities, aliases)
        LOGGER.warning(
            "Прогрев модели: %d устройств, промпт %d символов",
            len(entities),
            len(prompt),
        )
        import time

        started = time.monotonic()
        await client.async_chat(server.url, prompt, "включи свет в зале")
        LOGGER.warning("Прогрев закончен за %.0f с", time.monotonic() - started)
    except Exception as err:  # noqa: BLE001 - warm-up must never break the setup
        LOGGER.warning("Local intent warm-up skipped: %s", err, exc_info=True)
        return
    LOGGER.warning("Модель прогрета: %d устройств", len(entities))


async def async_update_options(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Apply updated provider settings."""
    await hass.config_entries.async_reload(entry.entry_id)
