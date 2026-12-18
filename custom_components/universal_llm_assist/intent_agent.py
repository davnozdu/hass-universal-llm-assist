"""Run Russian voice commands through the local FunctionGemma model.

The handler is not a Home Assistant entity: it is called by the plugin's
conversation agent when the entry's provider is ``local``. Simple phrases are
resolved by :mod:`fast_path` without touching the model at all.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from homeassistant.components import conversation
from homeassistant.const import ATTR_ENTITY_ID
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_call_later

from .budget import Deadline
from .llama import LlamaError
from . import catalog
from .listen_cue import mark_expecting
from .fast_path import choose as fast_choose
from .confirm import (
    is_affirmation,
    is_negation,
    is_negation_start,
    entity_ids_of,
    is_related,
    phrase_stems,
    rollback_calls,
    snapshot_states,
)
from .fast_path import (
    EVERY_WORDS,
    FILLER,
    GENERIC,
    OFF_WORDS,
    ON_WORDS,
    explained_tokens,
    HOUSE_PLACES,
    TRANSPORT_HINTS,
    WHOLE_HOUSE_RE,
    canonical,
    fix_room_typos,
    light_words_only,
    names_appliance,
    drop_mass,
    pick_fallback,
    drop_switch_on_question,
    steer_light,
    has_action_verb,
    has_signal,
    match as fast_match,
    normalize,
    apply_area_aliases,
    light_only_phrase,
    mentions_light,
    names_place,
    place_words,
    room_hit,
    score as fast_score,
    sensor_kinds,
)
from . import model_prompt
from .intents import (
    BUTTON_SERVICES,
    COVER_SERVICES,
    DOMAINS,
    HVAC_MODES,
    LOCK_SERVICES,
    VALVE_SERVICES,
    is_transport_sensor,
    VACUUM_SERVICES,
    is_service_sensor,
    usable_for_voice,
    collapse_duplicates,
    MEDIA_SERVICES,
    SERVICES,
    Action,
    Entity,
    brightness_from_step,
    color_kwargs,
    openai_tools,
    parse_calls,
    pick_status_states,
    command_speech,
    state_speech,
    summarize_states,
    system_prompt,
    tools_schema,
)

LOGGER = logging.getLogger(__name__)

# Чтение состояния: ничего не переключает, значит и подтверждать нечего.
READ_ONLY_ACTIONS = ("get_device_status",)


def prohibited(text: str) -> bool:
    """A negative instruction must stop the cascade, including learned rules."""
    return bool(re.search(
        r"\bне (?:\w+ ){0,3}(?:включ|выключ|отключ|вруб|выруб|погас|гас|потуш|зажг|откр|закр|"
        r"запуск|запуст|трог|меня|переключ|став|постав|прибав|убав|делай|сделай|подним|опуск)\w*", text
    ))


def asks_whole_house(phrase: str) -> bool:
    """Фраза просит свет всего дома: «весь свет», «в доме», «везде», «выключи свет».

    Групповой вызов без комнаты — самый широкий из возможных, поэтому его пускаем
    только когда фраза сама об этом говорит.
    """
    text = canonical(phrase)
    words = set(text.split())
    if WHOLE_HOUSE_RE.search(text) or words & EVERY_WORDS:
        return True
    return light_words_only(text) and not place_words(text)


def status_question(text: str) -> bool:
    return bool(re.search(
        r"\b(?:горит|горят|работает|работают|включен[аоы]?|выключен[аоы]?|открыт[аоы]?|закрыт[аоы]?|"
        r"статус|состояние)\b", text
    ))


class LocalModelError(Exception):
    """The local model did not answer."""


@dataclass
class IntentSettings:
    """Where the model lives and how long to wait for it."""

    model: str = "functiongemma-ha-ru"
    timeout: int = 10
    fast: bool = True
    filtered: bool = True
    model_enabled: bool = True
    budget: float = 5.0
    confirm: bool = False
    confirm_window: float = 6.0
    area_aliases: dict[str, str] = field(default_factory=dict)


class LocalModelClient:
    """Minimal OpenAI-compatible client for the llama-server child process."""

    def __init__(self, hass: HomeAssistant, settings: IntentSettings) -> None:
        self._session = async_get_clientsession(hass)
        self._settings = settings

    async def async_chat(
        self, url: str, system: str, user: str, timeout: float | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 160,
            # Tool schemas are NOT sent: FunctionGemma expands them to ~2000 tokens and the
            # model was trained on the compact text description inside the system prompt.
            "stream": False,
        }
        try:
            async with asyncio.timeout(timeout or self._settings.timeout):
                response = await self._session.post(f"{url}/v1/chat/completions", json=payload)
                body = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, ValueError) as err:
            raise LocalModelError(f"model did not answer: {err}") from err
        choices = body.get("choices") if isinstance(body, dict) else None
        if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                and isinstance(choices[0].get("message"), dict)):
            raise LocalModelError(f"unexpected answer: {str(body)[:200]}")
        if choices[0].get("finish_reason") == "length":
            raise LocalModelError("incomplete model output")
        return choices[0]["message"]


class LocalIntentHandler:
    """Russian speech -> Home Assistant service calls, fully on this machine."""

    def __init__(
        self,
        hass: HomeAssistant,
        llama: Any,
        settings: IntentSettings | None = None,
        learned: Any = None,
        on_learned: Any = None,
        history: Any = None,
    ) -> None:
        self.hass = hass
        self._history = history
        # После «нет» помним, какие приборы были неверными: (время, приборы, основы слов фразы).
        self._rejected: dict[str, tuple[float, set[str], set[str]]] = {}
        self._llama = llama
        self._settings = settings or IntentSettings()
        self._client = LocalModelClient(hass, self._settings)
        self._learned = learned
        self._on_learned = on_learned
        # Последний прибор разговора и недоговорённое уточнение. Обе памяти
        # ограничены временем: разговор может длиться сутки, а состояние — нет.
        self._last_entity: dict[str, tuple[str, float]] = {}
        self._pending: dict[str, tuple[float, list[str], list[tuple[str, dict[str, Any]]]]] = {}
        # Ждём «верно?»: фраза, что сделали и как это откатить.
        self._confirm: dict[
            str, tuple[float, str, list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]
        ] = {}

    # --- ограниченная память -------------------------------------------

    REJECT_TTL = 600.0
    LAST_TTL = 3600.0
    CONFIRM_LIMIT = 32
    PENDING_TTL = 90.0
    PENDING_LIMIT = 32
    LAST_LIMIT = 256

    def refresh_learned(self, learned: Any) -> None:
        """Выученные команды могли пополниться другим запросом — берём свежие."""
        if learned is not None:
            self._learned = learned

    def _now(self) -> float:
        return asyncio.get_running_loop().time()

    def _prune(self) -> None:
        now = self._now()
        # Время лежит в разных местах кортежей: у «последнего прибора» вторым полем,
        # у недоговорённого уточнения — первым. Один доступ на оба хранилища.
        for store, ttl, limit, at in (
            (self._last_entity, self.LAST_TTL, self.LAST_LIMIT, 1),
            (self._pending, self.PENDING_TTL, self.PENDING_LIMIT, 0),
            # На «нет» человеку нужно время: окно «верно?» живёт не меньше двадцати
            # секунд, даже если в настройках стоит шесть.
            (self._confirm, max(self._settings.confirm_window, 20.0), self.CONFIRM_LIMIT, 0),
            (self._rejected, self.REJECT_TTL, self.CONFIRM_LIMIT, 0),
        ):
            for key in [key for key, value in store.items() if now - value[at] > ttl]:
                store.pop(key, None)
            while len(store) > limit:
                store.pop(min(store, key=lambda key: store[key][at]), None)

    def _take_pending(self, conversation_id: str | None) -> tuple[list[str], list[tuple[str, dict[str, Any]]]] | None:
        """Уточнение принадлежит только своему диалогу."""
        self._prune()
        item = self._pending.pop(conversation_id, None)
        if item is None:
            return None
        _, ids, actions = item
        return ids, actions

    def _remember_pending(
        self, conversation_id: str, ids: list[str], actions: list[tuple[str, dict[str, Any]]]
    ) -> None:
        self._prune()
        self._pending[conversation_id] = (self._now(), list(ids), list(actions))

    def _take_confirm(
        self, conversation_id: str | None
    ) -> tuple[str, list[tuple[str, dict[str, Any]]], list[dict[str, Any]]] | None:
        """Незакрытый вопрос «верно?» в пределах окна."""
        self._prune()
        item = self._confirm.pop(conversation_id, None)
        if item is None:
            return None
        _, phrase, actions, snapshot = item
        return phrase, actions, snapshot

    def _remember_confirm(
        self,
        conversation_id: str,
        phrase: str,
        actions: list[tuple[str, dict[str, Any]]],
        snapshot: list[dict[str, Any]],
    ) -> None:
        self._prune()
        self._confirm[conversation_id] = (self._now(), phrase, list(actions), list(snapshot))
        self._log("executed", phrase=phrase, actions=[[name, arguments] for name, arguments in actions])

    def _log(self, event: str, **data: Any) -> None:
        """Записать событие в журнал для будущего обучения (в потоке, без ожидания)."""
        if self._history is None:
            return
        record = {"event": event, **data}
        self.hass.async_add_executor_job(self._history.append, record)

    def _without_rejected(
        self, conversation_id: str | None, text: str, entities: list[Entity]
    ) -> list[Entity]:
        """Приборы, которые человек только что отверг по «нет», в похожей фразе не предлагаем."""
        self._prune()
        item = self._rejected.get(conversation_id or "")
        if item is None or not is_related(item[2], text):
            return entities
        kept = [entity for entity in entities if entity.entity_id not in item[1]]
        if len(kept) != len(entities):
            LOGGER.debug("исключаю отвергнутые приборы: %s", sorted(item[1]))
        return kept

    async def _async_rollback(self, snapshot: Sequence[dict[str, Any]]) -> None:
        """Вернуть приборы в то состояние, в котором они были до команды."""
        for domain, service, data in rollback_calls(snapshot):
            try:
                await self.hass.services.async_call(domain, service, data, blocking=False)
            except Exception as err:  # noqa: BLE001 — откат не должен ломать ответ
                LOGGER.warning("откат %s.%s не удался: %s", domain, service, err)

    def _remember_last(self, conversation_id: str, entity_id: str) -> None:
        self._last_entity[conversation_id] = (entity_id, self._now())
        self._prune()

    async def _async_answer_pending(
        self,
        user_input: conversation.ConversationInput,
        entities: list[Entity],
        ids: list[str],
        actions: list[tuple[str, dict[str, Any]]],
    ) -> conversation.ConversationResult | None:
        """Короткий ответ на переспрос: «второй», «ночник», «люстра»."""
        by_id = {entity.entity_id: entity for entity in entities}
        candidates = [by_id[item] for item in ids if item in by_id]
        reply = normalize(user_input.text)
        if candidates and all(e.domain == "script" for e in candidates):
            for alias, room in self._settings.area_aliases.items():
                root = normalize(room).rstrip("аяыио")
                if any(w.startswith(root) for w in reply.split()):
                    reply = alias
                    break
        chosen = fast_choose(reply, candidates)
        if chosen is None:
            return None
        resolved = [
            Action(name, {**arguments, ("script_id" if name == "run_script" else "entity_id"): chosen.entity_id}) for name, arguments in actions
        ]
        return await self._async_run_actions(user_input, resolved, entities, user_input.text, learn=False, ask=False)

    async def async_handle(
        self, user_input: conversation.ConversationInput
    ) -> conversation.ConversationResult | None:
        """Handle one phrase.

        Returns None when the local engine is not sure: the caller may then escalate
        to a cloud agent (opt-in) instead of answering «Не понял».
        """
        # Вежливые слова и инфинитив снимаем сразу: «не могла бы ты включить свет» —
        # просьба, а не запрет, и «выключить свет в доме» — та же команда.
        text = canonical(user_input.text)
        if prohibited(text):
            self._prune()
            if self._settings.confirm and user_input.conversation_id in self._confirm:
                # «Нет, не включай» в ответ на «Верно?» — это «нет», а не новый запрет:
                # сделанное откатываем, как после простого «нет».
                entities = entities_of(self.hass, self._settings.filtered, set())
                answer = await self._async_confirm_step(user_input, entities, negative=True)
                if answer is not None:
                    return answer
            self._pending.pop(user_input.conversation_id, None)
            self._confirm.pop(user_input.conversation_id, None)
            return self._result(user_input, "Ничего не меняю.", keep=False)
        learned_ids = self._learned.entity_ids() if self._learned is not None else set()
        entities = entities_of(self.hass, self._settings.filtered, learned_ids)
        if status_question(text):
            self._pending.pop(user_input.conversation_id, None)
            self._confirm.pop(user_input.conversation_id, None)
            matches = await self.async_dry_run(user_input.text, entities)
            if matches and all(a.name == "get_device_status" for a in matches):
                answer = await self._async_run_actions(user_input, matches, entities, user_input.text, ask=False)
                if answer is not None:
                    return answer
            # Свой разбор вопрос не понял — пусть ответит облако (если включено),
            # а не тупик «Уточните…», после которого человек остаётся ни с чем.
            return None
        pending = self._take_pending(user_input.conversation_id)
        if pending is not None:
            answer = await self._async_answer_pending(user_input, entities, *pending)
            if answer is not None:
                LOGGER.debug("уточнение разрешено: %s", user_input.text)
                return answer

        answer = await self._async_confirm_step(user_input, entities)
        if answer is not None:
            return answer
        entities = self._without_rejected(user_input.conversation_id, text, entities)

        phrase = user_input.text
        fixed = fix_room_typos(text, entities, self._settings.area_aliases)
        if fixed != text:
            # «в зали» -> «в зал»: распознавание исказило комнату, и дальше по конвейеру
            # идёт исправленная фраза, иначе защита неизвестной комнаты отдаст её облаку.
            LOGGER.debug("комната исправлена: %s -> %s", text, fixed)
            text = phrase = fixed
        # Выученное и подтверждённое (active) правило имеет высший приоритет:
        # после 3 подтверждений команда выполняется сразу и больше не спрашивает «Верно?».
        if self._learned is not None:
            known = self._learned.lookup(phrase, [item.entity_id for item in entities])
            if known:
                LOGGER.debug("learned rule: %s", phrase)
                actions = [Action(name, dict(arguments)) for name, arguments in known]
                result = await self._async_run_actions(
                    user_input,
                    actions,
                    entities,
                    phrase,
                    learn=False,
                    ask=False,
                )
                if result is not None:
                    return result

        normalized = apply_area_aliases(text, self._settings.area_aliases)
        if mentions_light(normalized) and light_only_phrase(normalized):
            unknown = [word for word in place_words(WHOLE_HOUSE_RE.sub(" ", normalized))
                       if word not in HOUSE_PLACES and not any(names_place(e, word) for e in entities)]
            if unknown:
                # Комнаты с таким именем в доме нет. Модель здесь угадала бы соседнюю
                # комнату, поэтому её не спрашиваем, но и не отвечаем тупиком: фразу
                # получает третий этап (облако), если он включён.
                LOGGER.debug("неизвестная комната %s: на третий этап", unknown)
                return None
        fast = fast_match(phrase, entities, self._settings.area_aliases) if self._settings.fast else None
        LOGGER.debug(
            "шаблон: «%s» -> %s",
            phrase,
            [(item.name, item.arguments.get("entity_id")) for item in fast] if fast else None,
        )
        if fast and fast[0].name == "script_mismatch":
            # Сценария с таким названием и комнатой нет: модель тут выбрала бы соседний
            # сценарий, а облако видит весь дом — отдаём фразу ему.
            LOGGER.debug("сценарий не найден: на третий этап")
            return None
        if fast and fast[0].name == "clarify":
            arguments = fast[0].arguments
            ids = [str(item) for item in arguments.get("candidates") or []]
            by_id = {entity.entity_id: entity for entity in entities}
            names = [by_id[item].name for item in ids if item in by_id]
            if len(names) >= 2:
                name = str(arguments.get("action") or "set_device_state")
                params = {k: v for k, v in arguments.items() if k not in ("action", "candidates")}
                if "media_action" in params:
                    params["action"] = params.pop("media_action")
                template = [(name, params)]
                self._remember_pending(user_input.conversation_id, ids, template)
                variants = " или ".join(names[:3])
                return self._result(user_input, f"Уточните: {variants}?")

        if fast:
            LOGGER.debug("fast path: %s", phrase)
            answer = await self._async_run_actions(user_input, fast, entities, phrase)
            if answer is not None:
                return answer
            # Шаблон разобрал фразу в вызов, который не прошёл проверку или ничего не
            # сделал. Это не повод отвечать «Уточните»: пусть попробует модель, а за ней облако.
            LOGGER.debug("шаблон не сработал, дальше по конвейеру: %s", phrase)

        actions = await self._async_model_actions(phrase, entities)
        if not actions:
            return None
        return await self._async_run_actions(user_input, actions, entities, phrase, short=True)

    async def _async_confirm_step(
        self, user_input: conversation.ConversationInput, entities: list[Entity], negative: bool = False
    ) -> conversation.ConversationResult | None:
        """Ответ на вопрос «верно?» из прошлой реплики.

        «Нет» — пытаемся откатить сделанное и просим новую формулировку.
        Учитываем только явное подтверждение в этом разговоре.
        """
        if not self._settings.confirm:
            return None
        remembered = self._take_confirm(user_input.conversation_id)
        if remembered is None:
            if is_affirmation(user_input.text) or is_negation(user_input.text):
                return self._result(user_input, "Сейчас нечего подтверждать.", keep=False)
            return None
        phrase, actions, snapshot = remembered
        if negative or is_negation(user_input.text) or is_negation_start(user_input.text):
            LOGGER.warning("откат: «%s» сделано неверно", phrase)
            self._rejected[user_input.conversation_id or ""] = (
                self._now(), entity_ids_of(actions), phrase_stems(phrase)
            )
            self._log(
                "rejected",
                phrase=phrase,
                actions=[[name, arguments] for name, arguments in actions],
                said=user_input.text,
            )
            if self._learned is not None:
                self._learned.unconfirm(phrase)
                if self._on_learned is not None:
                    await self._on_learned()
            await self._async_rollback(snapshot)
            # Повторный разбор может снова выполнить только что отменённое действие.
            return self._result(user_input, "Понял. Повторите команду другими словами.", keep=False)
        if is_affirmation(user_input.text):
            self._rejected.pop(user_input.conversation_id or "", None)
            self._log("confirmed", phrase=phrase, actions=[[name, arguments] for name, arguments in actions])
            if self._learned is not None:
                status = self._learned.confirm(phrase, actions, [e.entity_id for e in entities])
                if self._learned.dirty and self._on_learned is not None:
                    await self._on_learned()
            return self._result(user_input, "Хорошо.", keep=False)
        LOGGER.debug("окно «верно?» закрыто другой фразой: %s", user_input.text)
        return None


    def _validated(self, conversation_id, actions, entities, phrase) -> list[Action]:
        """Resolve the entire batch before making the first service call."""
        by_id = {e.entity_id: e.domain for e in entities}
        result = []
        for action in actions:
            name, args = action.name, dict(action.arguments)
            if name in ("run_script", "activate_scene"):
                domain = "script" if name == "run_script" else "scene"
                if by_id.get(args.get(domain + "_id")) != domain:
                    raise ValueError("unknown script or scene")
                result.append(action)
                continue
            if not any(args.get(k) for k in ("entity_id", "entity_ids", "area", "domain")):
                raise ValueError("missing target")
            ids = self._resolve(conversation_id, args, entities)
            if not ids:
                raise ValueError("unknown target")
            domains = {by_id[i] for i in ids}
            if name == "get_device_status":
                result.append(action)
                continue
            if (args.get("entity_id") == "all" or not args.get("entity_id") and not args.get("entity_ids")) and args.get("area") in (None, "", "дом"):
                if domains != {"light"} or not asks_whole_house(phrase):
                    raise ValueError("unrequested group")
            if name == "set_device_state":
                service = args.get("service")
                if service in ("open", "close"):
                    allowed = {"cover", "valve"} | ({"lock"} if service == "open" else set())
                elif service == "stop":
                    allowed = {"cover", "valve", "vacuum"}
                elif service in ("lock", "unlock"):
                    allowed = {"lock"}
                elif service in ("start", "pause", "return_to_base"):
                    allowed = {"vacuum"}
                elif service == "press":
                    allowed = {"button"}
                elif service in SERVICES:
                    allowed = {
                        "light", "switch", "fan", "humidifier", "climate",
                        "media_player", "input_boolean", "vacuum",
                        "valve", "water_heater", "siren",
                    }
                    if service == "turn_on":
                        allowed.add("button")
                else:
                    raise ValueError("unknown service")
                spare = args.pop("fallback_ids", None)
                if spare:
                    if not isinstance(spare, list) or any(by_id.get(i) != "light" for i in spare):
                        raise ValueError("unknown fallback")
                    ids = pick_fallback(ids, spare, self._is_on, service) or ids
                if "delay_min" in args and not 0 < float(args["delay_min"]) <= 1440:
                    raise ValueError("bad delay")
            elif name == "media_control":
                allowed = {"media_player"}
                if args.get("action") not in MEDIA_SERVICES:
                    raise ValueError("bad media action")
            elif name == "set_light_color":
                allowed = {"light"}
                color_kwargs(args["color"])
            elif name == "set_mode":
                allowed = {"climate"}
                if args.get("mode") not in HVAC_MODES:
                    raise ValueError("bad mode")
            elif name in ("set_brightness", "set_device_value"):
                allowed = {"light"} if name == "set_brightness" else {
                    "climate", "cover", "fan", "humidifier", "water_heater", "media_player"}
                key = "value" if args.get("value") is not None else "step"
                value = float(args[key])
                if not math.isfinite(value) or ("cover" in domains and key == "step"):
                    raise ValueError("invalid value")
                percent = {"cover", "light", "fan", "humidifier", "media_player"}
                if domains & percent and not (-100 if key == "step" else 0) <= value <= 100:
                    raise ValueError("invalid percentage")
            else:
                raise ValueError("unknown action")
            if not domains <= allowed:
                raise ValueError("wrong domain")
            for key in ("entity_id", "entity_ids", "area", "domain"):
                args.pop(key, None)
            args.update({"entity_id": ids[0]} if len(ids) == 1 else {"entity_ids": list(dict.fromkeys(ids))})
            result.append(Action(name, args))
        return result

    async def _async_run_actions(
        self,
        user_input: conversation.ConversationInput,
        actions: Sequence[Action],
        entities: list[Entity],
        phrase: str,
        short: bool = False,
        learn: bool = True,
        ask: bool | None = None,
        approved: list[tuple[str, dict]] | None = None,
    ) -> conversation.ConversationResult | None:
        """Выполнить вызовы и, если включён режим подтверждения, спросить «верно?».

        `ask=False` — команда уже подтверждена трижды: спрашивать больше не о чем.
        """
        ask = self._settings.confirm if ask is None else ask
        try:
            actions = self._validated(user_input.conversation_id, actions, entities, phrase)
        except (ValueError, KeyError, TypeError, OverflowError) as err:
            # Вызов не прошёл проверку — дальше по конвейеру (модель, затем облако).
            LOGGER.debug("вызов отклонён проверкой (%s): %s", err, phrase)
            return None
        if approved and approved == [(a.name, a.arguments) for a in actions]:
            ask = learn = False
        ask = ask and not all(item.name in READ_ONLY_ACTIONS for item in actions)
        snapshot = snapshot_states(self.hass, actions) if ask else []
        pairs = [(item.name, dict(item.arguments)) for item in actions]
        text, acted = await self._async_execute(
            user_input.conversation_id, actions, entities, short=short
        )
        if not acted:
            return None
        # Чтение датчика — не команда: подтверждать нечего и запоминать нечего.
        # Иначе «какая температура в спальне» попадала в кэш как команда, а на
        # следующий раз отвечала выученным (и неверным) прибором.
        if all(item.name in READ_ONLY_ACTIONS for item in actions):
            return self._result(user_input, text, keep=False)
        if ask:
            self._remember_confirm(user_input.conversation_id or "", phrase, pairs, snapshot)
        elif learn and not self._settings.confirm and self._learned is not None:
            status = self._learned.record(phrase, pairs, [item.entity_id for item in entities])
            if self._learned.dirty and self._on_learned is not None:
                await self._on_learned()
        if ask:
            text = f"{text} Верно?"
        # Без вопроса сессию не держим: иначе колонка продолжает слушать и «висит».
        return self._result(user_input, text, keep=ask)

    CONTROLLABLE_DOMAINS = (
        "light", "switch", "fan", "humidifier", "media_player", "climate",
        "input_boolean", "vacuum", "cover", "script", "scene", "button",
    )

    def controllable_states(self) -> dict[str, dict[str, Any]]:
        """Снимок состояния приборов до облачной попытки: по нему видно, что она сделала."""
        result: dict[str, dict[str, Any]] = {}
        for state in self.hass.states.async_all():
            domain = state.entity_id.split(".", 1)[0]
            if domain not in self.CONTROLLABLE_DOMAINS:
                continue
            result[state.entity_id] = {
                "entity_id": state.entity_id,
                "state": state.state,
                "brightness": state.attributes.get("brightness"),
                "volume": state.attributes.get("volume_level"),
                "temperature": state.attributes.get("temperature"),
                "last_triggered": state.attributes.get("last_triggered"),
            }
        return result

    async def async_note_escalation(
        self,
        user_input: conversation.ConversationInput,
        before: dict[str, dict[str, Any]],
        result: conversation.ConversationResult,
    ) -> None:
        """Облако ответило: спросить «верно?» и запомнить, что именно изменилось.

        Действия облака нам не видны, поэтому берём разницу состояний до и после:
        так подтверждённая фраза попадёт в кэш вместе с настоящими вызовами.
        """
        # Do not attribute unrelated changes from other automations to this request.
        context_id = getattr(getattr(user_input, "context", None), "id", None)
        if not context_id:
            return
        changed: list[tuple[str, dict[str, Any]]] = []
        snapshot: list[dict[str, Any]] = []
        for entity_id, previous in before.items():
            state = self.hass.states.get(entity_id)
            if state is None:
                continue
            if context_id not in (state.context.id, state.context.parent_id):
                continue
            domain = entity_id.split(".", 1)[0]
            if domain == "script":
                if state.attributes.get("last_triggered") != previous.get("last_triggered") or state.state != previous["state"]:
                    changed.append(("run_script", {"script_id": entity_id}))
                continue
            if domain == "scene":
                if state.state != previous["state"]:
                    changed.append(("activate_scene", {"scene_id": entity_id}))
                continue
            if domain == "button":
                if state.state != previous["state"]:
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "press"}))
                continue
            if state.state == previous["state"]:
                continue
            if domain == "vacuum":
                if state.state == "cleaning":
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "start"}))
                    snapshot.append(previous)
                elif state.state in ("returning", "docked"):
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "return_to_base"}))
                    snapshot.append(previous)
                elif state.state == "paused":
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "pause"}))
                    snapshot.append(previous)
                continue
            if domain == "cover":
                if state.state in ("open", "opening"):
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "open"}))
                    snapshot.append(previous)
                elif state.state in ("closed", "closing"):
                    changed.append(("set_device_state", {"entity_id": entity_id, "service": "close"}))
                    snapshot.append(previous)
                continue
            if state.state not in ("on", "off") or previous["state"] not in ("on", "off"):
                continue
            service = "turn_on" if state.state == "on" else "turn_off"
            arguments: dict[str, Any] = {"entity_id": entity_id, "service": service}
            changed.append(("set_device_state", arguments))
            snapshot.append(previous)
        if not changed:
            return
        if not self._settings.confirm:
            if self._learned is not None:
                entities = entities_of(self.hass, filtered=False)
                self._learned.record(user_input.text, changed, [item.entity_id for item in entities])
                if self._learned.dirty and self._on_learned is not None:
                    await self._on_learned()
            return
        self._remember_confirm(
            user_input.conversation_id or "", user_input.text, changed, snapshot
        )
        speech = getattr(result.response, "speech", None) or {}
        plain = str(speech.get("plain", {}).get("speech") or "")
        if plain:
            result.response.async_set_speech(f"{plain} Верно?")
            result.continue_conversation = True
            mark_expecting(f"{plain} Верно?")
        LOGGER.warning("облако изменило %s приборов, жду подтверждения", len(changed))

    @staticmethod
    def _select_prompt_entities(
        phrase: str,
        entities: list[Entity],
        area_aliases: dict[str, str] | None = None,
        limit: int = 30,
    ) -> list[Entity]:
        """Узкий релевантный список для маленькой 270M-модели: быстрее и меньше галлюцинаций."""
        if len(entities) <= limit:
            return entities
        text = apply_area_aliases(normalize(phrase), area_aliases or {})
        places = place_words(text)
        picked: list[Entity] = []
        seen: set[str] = set()

        def add(item: Entity) -> None:
            if item.entity_id not in seen and len(picked) < limit:
                seen.add(item.entity_id)
                picked.append(item)

        # 1. Все скрипты, сцены и пылесосы — их обычно немного, но их чаще всего просят свободными словами.
        for item in entities:
            if item.domain in ("script", "scene", "vacuum", "weather"):
                add(item)
        if any(hint in text for hint in TRANSPORT_HINTS):
            for item in entities:
                if item.domain == "sensor" and is_transport_sensor(item.entity_id):
                    add(item)
        # 2. Сущности с прямым совпадением по словам фразы (по убыванию score).
        scored = sorted(
            ((fast_score(item, text), item) for item in entities if item.entity_id not in seen),
            key=lambda pair: pair[0],
            reverse=True,
        )
        for val, item in scored:
            if val > 0:
                add(item)
        # 2б. Прибор назван одним словом своего имени: «увлажнитель» при имени
        # «Увлажнитель спальня», «дверь» при «Входная дверь». Полного совпадения нет,
        # но без этого прибор вытесняют комнаты и модель отвечает «Не команда.».
        named = {
            word
            for word in text.split()
            if len(word) >= 4 and word not in FILLER and word not in GENERIC and word not in places
            and not any(word.startswith(verb) for verb in ON_WORDS + OFF_WORDS)
        }
        if named:
            partial = sorted(
                (
                    (len(explained_tokens(item, named)), item)
                    for item in entities
                    if item.entity_id not in seen
                ),
                key=lambda pair: pair[0],
                reverse=True,
            )
            for count, item in partial:
                if count > 0:
                    add(item)
        # 3. Сущности из упомянутой комнаты.
        for item in entities:
            if item.area and room_hit(item.area, text):
                add(item)
            elif places and any(names_place(item, p) for p in places):
                add(item)
        # 4. Добиваем до лимита по приоритету доменов.
        for item in entities:
            add(item)
        return picked

    @classmethod
    def model_system(
        cls,
        phrase: str,
        entities: list[Entity],
        area_aliases: dict[str, str] | None = None,
        style: str | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Промпт модели для фразы. Начало (инструменты, все зоны дома, сценарии, сцены,
        пылесос, погода) одинаково у любой фразы — llama-server берёт его из кэша."""
        areas = sorted({e.area for e in entities if e.area})
        if (style or model_prompt.PROMPT_STYLE) == "full" and len(entities) <= model_prompt.FULL_HOUSE_MAX:
            # Весь дом в постоянном порядке: промпт не зависит от фразы и целиком лежит в кэше.
            return model_prompt.build(entities, area_aliases, all_areas=areas)
        chosen = cls._select_prompt_entities(phrase, entities, area_aliases)
        return model_prompt.build(chosen, area_aliases, all_areas=areas, stable_first=True)

    async def _async_model_actions(self, phrase: str, entities: list[Entity]) -> list[Action] | None:
        """Спросить локальную модель. None — она не ответила или это не команда дому."""
        if not self._settings.model_enabled:
            LOGGER.debug("второй этап выключен в настройках: %s", phrase)
            return None
        if self._llama is None:
            return None
        if not has_signal(phrase, entities):
            # Вопрос не про дом: локальная модель на таком придумывает вызов прибора.
            LOGGER.debug("не команда дому, модель не спрашиваем: %s", phrase)
            return None
        system, handles = self.model_system(phrase, entities, self._settings.area_aliases)
        deadline = Deadline(self._settings.budget)
        try:
            async with asyncio.timeout(deadline.remaining()):
                url = await self._llama.ensure()
                message = await self._client.async_chat(
                    url,
                    system,
                    phrase,
                    timeout=deadline.remaining(),
                )
        except (LocalModelError, LlamaError, OSError, TimeoutError) as err:
            LOGGER.warning(
                "модель недоступна, бюджет %.1f с (потрачено %.1f с): %s",
                deadline.seconds,
                deadline.elapsed(),
                err or "таймаут",
            )
            return None
        LOGGER.debug("модель ответила за %.1f с (бюджет %.1f)", deadline.elapsed(), deadline.seconds)
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            return None
        actions = []
        for call in calls:
            action = self._action_from_tool_call(call)
            if action is None:
                return None
            actions.append(action)
        if not actions:
            content = str(message.get("content") or "")
            actions = parse_calls(content)
            if len(actions) != model_prompt.count_call_markers(content):
                # Вызов недописан или испорчен: лучше облако, чем половина команды.
                return None
            if not actions:
                # «Не команда.» или пустой ответ: модель честно отказалась.
                LOGGER.debug("модель: не команда дому: %s", phrase)
                return None
        # Модель видит приборы под номерами: переводим номера обратно в entity_id.
        actions = [Action(a.name, model_prompt.resolve(a.arguments, handles)) for a in actions]
        # Чиним мелкие огрехи маленькой модели: точка в конце, перепутанный ключ или 1-2 символа в entity_id.
        known = {item.entity_id for item in entities}
        for action in actions:
            if action.name == "run_script" and "script_id" not in action.arguments and isinstance(action.arguments.get("entity_id"), str):
                action.arguments["script_id"] = action.arguments.pop("entity_id")
            if action.name == "activate_scene" and "scene_id" not in action.arguments and isinstance(action.arguments.get("entity_id"), str):
                action.arguments["scene_id"] = action.arguments.pop("entity_id")
            for key in ("entity_id", "script_id", "scene_id"):
                target = action.arguments.get(key)
                if not isinstance(target, str) or target in ("all", "last") or target in known:
                    continue
                if target.endswith(".") and target[:-1] in known:
                    action.arguments[key] = target[:-1]
                    continue
                if "." in target:
                    dom = target.split(".", 1)[0]
                    same_dom = [eid for eid in known if eid.startswith(dom + ".")]
                    close = difflib.get_close_matches(target, same_dom, n=2, cutoff=0.88)
                    if len(close) == 1:
                        action.arguments[key] = close[0]
        LOGGER.debug("модель предложила: %s", [(a.name, a.arguments) for a in actions])
        # Вопрос «какая температура на кухне» модель закрывала включением трёх ламп.
        actions = drop_switch_on_question(actions, phrase)
        actions = steer_light(phrase, actions, entities)
        LOGGER.debug(
            "после фильтра вопроса: kinds=%s verbs=%s -> %s",
            sensor_kinds(phrase),
            has_action_verb(phrase),
            [(a.name, a.arguments) for a in actions],
        )
        kept = drop_mass(actions, phrase)
        return kept if kept and len(kept) == len(actions) else None

    async def async_dry_run(self, phrase: str, entities: list[Entity]) -> list[Action] | None:
        """Тот же разбор фразы, но без выполнения: нужен проверке выученных правил."""
        text = normalize(phrase)
        if prohibited(text):
            return None
        actions = fast_match(phrase, entities, self._settings.area_aliases) if self._settings.fast else None
        if not actions:
            actions = await self._async_model_actions(phrase, entities)
        if actions and actions[0].name == "clarify":
            return None
        if status_question(text) and actions:
            if any(a.name not in ("get_device_status", "set_device_state") for a in actions):
                return None
            return [Action("get_device_status", {k: v for k, v in a.arguments.items()
                                                  if k in ("entity_id", "entity_ids", "area", "domain", "state")})
                    for a in actions]
        if not actions:
            return None
        try:
            return self._validated("", actions, entities, phrase)
        except (ValueError, KeyError, TypeError, OverflowError):
            return None

    @staticmethod
    def _result(
        user_input: conversation.ConversationInput, speech: str, keep: bool = True
    ) -> conversation.ConversationResult:
        response = intent_helper.IntentResponse(language=user_input.language)
        response.async_set_speech(speech)
        if keep:
            # Колонка будет слушать ответ: синтез речи допишет сигнал «слушаю».
            mark_expecting(speech)
        return conversation.ConversationResult(
            response=response,
            conversation_id=user_input.conversation_id,
            continue_conversation=keep,
        )

    @callback
    def _action_from_tool_call(self, call: Any) -> Action | None:
        """Accept both `{"function": {...}}` and a flat shape."""
        function = call.get("function", call) if isinstance(call, dict) else None
        if not isinstance(function, dict) or "name" not in function:
            return None
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        return Action(function["name"], arguments) if isinstance(arguments, dict) else None

    async def _async_execute(
        self,
        conversation_id: str,
        actions: list[Action],
        entities: list[Entity],
        short: bool = False,
    ) -> tuple[str, int]:
        """Run the parsed calls; return the spoken text and how many calls actually ran.

        `short` включается на пути локальной модели: она умеет только вызывать
        инструменты и не умеет связно говорить, поэтому на выполненную команду
        довольно короткого «Выполнено локально». Показания датчиков остаются как есть.
        """
        if not actions:
            return "Не понял команду.", 0
        spoken: list[str] = []
        acted = 0
        for action in actions:
            try:
                speech = await self._async_run(conversation_id, action, entities)
            except (ValueError, KeyError) as err:
                LOGGER.debug("bad call %s: %s", action, err)
                spoken.append("Не понял команду.")
                continue
            if speech.startswith("Не нашёл"):
                spoken.append(speech)
                continue
            acted += 1
            reply = command_speech(action.name, speech, short)
            if reply not in spoken:
                spoken.append(reply)
        return " ".join(part for part in spoken if part), acted

    async def _async_run(self, conversation_id: str, action: Action, entities: list[Entity]) -> str:
        handlers = {
            "set_device_state": self._state,
            "set_brightness": self._brightness,
            "set_light_color": self._color,
            "set_device_value": self._value,
            "get_device_status": self._status,
            "media_control": self._media,
            "set_mode": self._mode,
            "run_script": self._script,
            "activate_scene": self._scene,
        }
        handler = handlers.get(action.name)
        if handler is None:
            raise ValueError(action.name)
        return await handler(conversation_id, action.arguments, entities)

    def _resolve(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> list[str]:
        """entity_id / last / area / domain -> concrete entity ids."""
        by_id = {item.entity_id: item for item in entities}
        many = arguments.get("entity_ids")
        if isinstance(many, list) and many:
            # Несколько приборов в одном вызове: «свет в туалете и в ванной».
            ids = [str(item) for item in many]
            return ids if all(item in by_id for item in ids) else []
        target = arguments.get("entity_id")
        if target == "last":
            self._prune()
            remembered = self._last_entity.get(conversation_id)
            last = remembered[0] if remembered else None
            return [last] if last in by_id else []
        area = arguments.get("area")
        domain = arguments.get("domain")
        if isinstance(target, str) and target in by_id:
            return [target]
        # Названный прибор, которого нет в доме, — это ошибка адресата, а не «весь дом».
        # Модель на 270M называет правдоподобные id (sensor.chunin_temperature), и откат
        # на «все лампы и розетки» давал ответ «Включено: Зал, Увлажнитель Зал…».
        if target is not None and target != "all":
            return []

        if target == "all" and not domain:
            # «весь свет» means lamps only, not every device in the house
            domain = "light"
        selected = list(by_id.values())
        if area:
            if not isinstance(area, str):
                return []
            if area != "дом":
                selected = [item for item in selected if item.area and item.area.casefold() == area.casefold()]
        if domain:
            selected = [item for item in selected if item.domain == domain]
            if domain == "light":
                # «Увлажнитель Зал» отдан в HA как light, но это техника: «выключи
                # весь свет» его не трогает.
                selected = [item for item in selected if not names_appliance(item)]
        elif area:
            selected = [
                item
                for item in selected
                if item.domain in ("light", "switch", "climate", "cover", "media_player")
            ]
        if not area and not domain:
            return []
        return [item.entity_id for item in selected]

    def _is_on(self, entity_id: str) -> bool:
        """Горит ли светильник сейчас."""
        state = self.hass.states.get(entity_id)
        return state is not None and state.state not in ("off", "unavailable", "unknown", "")

    async def _async_call_groups(
        self, groups: Sequence[tuple[str, str, list[str], dict[str, Any]]]
    ) -> None:
        """Вызвать службы: по одному вызову на группу, группы — одновременно.

        Один прибор передаётся строкой, как раньше; несколько — списком, и Home
        Assistant сам опрашивает их параллельно. Ответ ждёт, пока все приборы
        подтвердят команду (blocking), но не по очереди.
        """
        calls = [
            self.hass.services.async_call(
                domain,
                service,
                {ATTR_ENTITY_ID: ids[0] if len(ids) == 1 else list(ids), **payload},
                blocking=True,
            )
            for domain, service, ids, payload in groups
            if ids
        ]
        if len(calls) == 1:
            await calls[0]
        elif calls:
            results = await asyncio.gather(*calls, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    async def _state(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        service = arguments.get("service")
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл такой прибор."
        # «Выключи свет»: если основные светильники комнаты уже погашены, а ночник
        # или лента ещё горят — гасим их, иначе человек остаётся со светом.
        spare = pick_fallback(
            targets, arguments.get("fallback_ids") or [], self._is_on, service
        )
        if spare:
            targets = spare
        delay = arguments.get("delay_min")
        domain_map = {item.entity_id: item.domain for item in entities}

        async def call() -> None:
            # Один вызов на группу «домен + служба» со списком приборов: Home Assistant
            # выполняет их одновременно. По одному прибору с ожиданием каждого «выключи
            # весь свет» в доме на 20 светильников ждал бы 20 ответов подряд.
            groups: dict[tuple[str, str], list[str]] = {}
            for entity_id in targets:
                domain = domain_map.get(entity_id, entity_id.split(".", 1)[0])
                if service in COVER_SERVICES and domain == "cover":
                    key = ("cover", COVER_SERVICES[service])
                elif domain == "lock" and service in LOCK_SERVICES:
                    key = ("lock", LOCK_SERVICES[service])
                elif domain == "valve" and service in VALVE_SERVICES:
                    key = ("valve", VALVE_SERVICES[service])
                elif domain == "vacuum" and service in VACUUM_SERVICES:
                    key = ("vacuum", VACUUM_SERVICES[service])
                elif domain == "button" and service in BUTTON_SERVICES:
                    key = ("button", BUTTON_SERVICES[service])
                elif service in SERVICES:
                    key = (domain, SERVICES[service])
                else:
                    continue
                groups.setdefault(key, []).append(entity_id)
            await self._async_call_groups(
                [(domain, name, ids, {}) for (domain, name), ids in groups.items()]
            )

        if delay:
            async_call_later(
                self.hass, float(delay) * 60, lambda _now: self.hass.async_create_task(call())
            )
            return f"Выполню через {int(float(delay))} мин."
        await call()
        self._remember_last(conversation_id, targets[0])
        names = [next((i.name for i in entities if i.entity_id == t), t) for t in targets[:3]]
        verb = {
            "turn_on": "Включил",
            "turn_off": "Выключил",
            "toggle": "Переключил",
            "open": "Открыл",
            "close": "Закрыл",
            "start": "Запустил",
            "stop": "Остановил",
            "pause": "Поставил на паузу",
            "return_to_base": "Отправил на базу",
            "press": "Нажал",
            "lock": "Запер",
            "unlock": "Отпер",
        }.get(service, "Готово")
        if arguments.get("found_in"):
            # Прибора нет в названной комнате, а в доме он один: сказать, где он.
            return f"{verb}: {', '.join(names)} (это в комнате {arguments['found_in']})."
        return f"{verb}: {', '.join(names)}."

    async def _brightness(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл свет."
        percent = 0
        # Одинаковая яркость — один вызов на всех; при шаге у каждого своя.
        by_percent: dict[int, list[str]] = {}
        for entity_id in targets:
            state = self.hass.states.get(entity_id)
            if arguments.get("value") is not None:
                percent = max(0, min(100, int(float(arguments["value"]))))
            else:
                current = state.attributes.get("brightness") if state else None
                current_pct = round(current / 255 * 100) if current else None
                percent = brightness_from_step(current_pct, float(arguments.get("step", 0)))
            by_percent.setdefault(percent, []).append(entity_id)
        await self._async_call_groups(
            [("light", "turn_on", ids, {"brightness_pct": value}) for value, ids in by_percent.items()]
        )
        self._remember_last(conversation_id, targets[0])
        return f"Яркость {percent}%."

    async def _color(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл свет."
        payload = color_kwargs(arguments["color"])
        await self._async_call_groups([("light", "turn_on", list(targets), payload)])
        self._remember_last(conversation_id, targets[0])
        return "Готово."

    async def _value(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл прибор."
        domain_map = {item.entity_id: item.domain for item in entities}
        for entity_id in targets:
            domain = domain_map.get(entity_id, entity_id.split(".", 1)[0])
            if domain == "climate":
                if arguments.get("value") is not None:
                    await self.hass.services.async_call(
                        "climate",
                        "set_temperature",
                        {ATTR_ENTITY_ID: entity_id, "temperature": float(arguments["value"])},
                        blocking=True,
                    )
                elif arguments.get("step") is not None:
                    state = self.hass.states.get(entity_id)
                    current = state.attributes.get("temperature") if state else None
                    if current is None:
                        continue
                    await self.hass.services.async_call(
                        "climate",
                        "set_temperature",
                        {ATTR_ENTITY_ID: entity_id, "temperature": float(current) + float(arguments["step"])},
                        blocking=True,
                    )
            elif domain in ("fan", "humidifier", "media_player"):
                state = self.hass.states.get(entity_id)
                attrs = state.attributes if state is not None else {}
                current = {
                    "fan": attrs.get("percentage"),
                    "humidifier": attrs.get("humidity"),
                    "media_player": round(float(attrs["volume_level"]) * 100) if attrs.get("volume_level") is not None else None,
                }[domain]
                if arguments.get("value") is not None:
                    target = float(arguments["value"])
                elif current is not None:
                    target = float(current) + float(arguments.get("step", 0))
                else:
                    continue
                target = max(0, min(100, int(target)))
                service, payload = {
                    "fan": ("set_percentage", {"percentage": target}),
                    "humidifier": ("set_humidity", {"humidity": target}),
                    "media_player": ("volume_set", {"volume_level": target / 100}),
                }[domain]
                await self.hass.services.async_call(
                    domain, service, {ATTR_ENTITY_ID: entity_id, **payload}, blocking=True
                )
            elif domain == "water_heater" and arguments.get("value") is not None:
                await self.hass.services.async_call(
                    "water_heater",
                    "set_temperature",
                    {ATTR_ENTITY_ID: entity_id, "temperature": float(arguments["value"])},
                    blocking=True,
                )
            elif domain == "cover" and arguments.get("value") is not None:
                await self.hass.services.async_call(
                    "cover",
                    "set_cover_position",
                    {ATTR_ENTITY_ID: entity_id, "position": int(float(arguments["value"]))},
                    blocking=True,
                )
        self._remember_last(conversation_id, targets[0])
        return "Готово."

    async def _status(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        states = [self.hass.states.get(entity_id) for entity_id in targets]
        states = [state for state in states if state is not None]
        kind = arguments.get("state")
        if (
            len(states) == 1
            and arguments.get("entity_id") not in (None, "all")
            and not arguments.get("area")
        ):
            return state_speech(states[0])
        selected = pick_status_states(states, kind)
        if kind == "on" and not selected:
            lights_only = all(item.domain == "light" for item in entities if item.entity_id in targets)
            return "Сейчас ничего не горит." if lights_only else "Ничего не включено."
        if kind == "off" and not selected:
            return "Всё включено."
        return summarize_states(selected)

    async def _media(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        service = MEDIA_SERVICES.get(arguments.get("action", ""))
        targets = self._resolve(conversation_id, arguments, entities)
        if not service or not targets:
            return "Не понял."
        extra = {}
        if service == "volume_mute":
            extra = {"is_volume_muted": arguments.get("action") == "mute"}
        await self._async_call_groups([("media_player", service, list(targets), extra)])
        return "Готово."

    async def _mode(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        mode = arguments.get("mode")
        if not targets or mode not in HVAC_MODES:
            return "Не понял режим."
        await self._async_call_groups([("climate", "set_hvac_mode", list(targets), {"hvac_mode": mode})])
        self._remember_last(conversation_id, targets[0])
        return "Готово."

    async def _script(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        script_id = arguments.get("script_id", "")
        if not script_id.startswith("script."):
            return "Не нашёл сценарий."
        # Не blocking: сценарий с паузами держал бы ответ, и Assist крутил бы кольцо.
        await self.hass.services.async_call(
            "script", "turn_on", {ATTR_ENTITY_ID: script_id}, blocking=False
        )
        # Канал надо назвать: «Запустил сценарий» ничего не говорит о том, что включилось.
        state = self.hass.states.get(script_id)
        name = (state.attributes.get("friendly_name") if state is not None else None) or ""
        return f"Включил {name}.{self._offline_note(script_id)}" if name else f"Запустил сценарий.{self._offline_note(script_id)}"

    async def _scene(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        scene_id = arguments.get("scene_id", "")
        if not scene_id.startswith("scene."):
            return "Не нашёл сцену."
        await self.hass.services.async_call(
            "scene", "turn_on", {ATTR_ENTITY_ID: scene_id}, blocking=True
        )
        state = self.hass.states.get(scene_id)
        name = (state.attributes.get("friendly_name") if state is not None else None) or ""
        head = f"Включил сцену {name}." if name else "Включил сцену."
        return head + self._offline_note(scene_id)

    def _offline_note(self, entity_id: str) -> str:
        """Честная оговорка: если что-то из сценария сейчас без связи, сказать об этом.

        «Готово» на сценарий, половина которого недоступна, — обман: датчик движения
        в туалете тому примером.
        """
        dead = []
        for target in catalog.target_ids(self.hass, entity_id)[:12]:
            state = self.hass.states.get(target)
            if state is not None and state.state in ("unavailable", "unknown"):
                dead.append(target.split(".", 1)[-1].replace("_", " "))
        if not dead:
            return ""
        return " Нет связи: " + ", ".join(dead[:3]) + "."


DOMAIN_PRIORITY = {
    "light": 0,
    "switch": 1,
    "vacuum": 2,
    "media_player": 2,
    "climate": 3,
    "fan": 3,
    "humidifier": 3,
    "cover": 4,
    "input_boolean": 4,
    "scene": 5,
    "script": 6,
    "button": 6,
    "sensor": 7,
}
# Последняя страховка: если в доме окажется больше устройств, чем влезает в контекст,
# список режется по приоритету и это пишется в журнал. Обычно не срабатывает.
MAX_ENTITIES = 800


def _last_used(state: Any) -> float:
    """Когда сценарий запускали в последний раз — чтобы свежие стояли выше в списке."""
    moment = (state.attributes or {}).get("last_triggered")
    stamp = getattr(moment, "timestamp", None)
    return float(stamp()) if callable(stamp) else 0.0


def entities_of(
    hass: HomeAssistant, filtered: bool = True, keep: set[str] | None = None
) -> list[Entity]:
    """Everything the model may see: controllable devices, scripts, scenes, sensors.

    With `filtered` (по умолчанию) в список не попадают служебные поля приборов,
    дубли медиаплееров и датчики, кроме температуры, влажности и CO2: голосом
    управляют приборами, а не их настройками. `filtered=False` — полный дом,
    нужен проверке выученных команд: правило обязано найти свою сущность.
    `keep` — сущности из выученных команд: они остаются в списке при любом отборе.
    """
    areas = ar.async_get(hass)
    devices = dr.async_get(hass)
    registry = er.async_get(hass)
    keep_set = keep or set()
    # Универсальный фильтр настроек техники: если у одного устройства (пылесос, климат,
    # увлажнитель, медиаплеер, камера) есть 4+ вспомогательных switch/button без кириллицы
    # и голосовых алиасов, это внутренние настройки прибора, а не отдельные устройства.
    appliance_devices: set[str] = set()
    aux_counts: dict[str, int] = {}
    if filtered:
        for state in hass.states.async_all(DOMAINS):
            ent = registry.async_get(state.entity_id)
            if ent is None or not ent.device_id or ent.disabled_by is not None:
                continue
            if state.domain in ("vacuum", "climate", "humidifier", "fan", "media_player", "camera"):
                appliance_devices.add(ent.device_id)
            elif state.domain in ("switch", "button"):
                aux_counts[ent.device_id] = aux_counts.get(ent.device_id, 0) + 1
    noisy_devices = {dev_id for dev_id in appliance_devices if aux_counts.get(dev_id, 0) >= 4}

    rows: list[dict[str, Any]] = []
    for state in hass.states.async_all(DOMAINS):
        if state.domain not in DOMAINS:
            continue
        if (
            state.domain == "sensor"
            and state.entity_id not in keep_set
            and is_service_sensor(state.entity_id)
        ):
            # Заряд батарейки и уровень Wi-Fi модели не нужны: они только шумят.
            continue
        entry = registry.async_get(state.entity_id)
        if entry is not None and entry.disabled_by is not None:
            continue
        voice_aliases = tuple(str(a) for a in (getattr(entry, "aliases", None) or ()) if isinstance(a, str))
        display_name = (entry.name if entry is not None else None) or state.attributes.get("friendly_name") or state.entity_id
        if (
            filtered
            and state.entity_id not in keep_set
            and state.domain in ("switch", "button")
            and entry is not None
            and entry.device_id in noisy_devices
            and not voice_aliases
            and not re.search(r"[а-яА-ЯёЁ]", str(display_name))
        ):
            continue
        if (
            filtered
            and state.entity_id not in keep_set
            and not usable_for_voice(
                entity_id=state.entity_id,
                domain=state.domain,
                category=getattr(entry, "entity_category", None),
                device_class=state.attributes.get("device_class"),
            )
        ):
            continue
        area_id = entry.area_id if entry is not None else None
        if area_id is None and entry is not None and entry.device_id is not None:
            # У большинства устройств комната задана на устройстве, а не на сущности:
            # без этого «какая температура на кухне» не знает, что кухня — кухня.
            device = devices.async_get(entry.device_id)
            area_id = device.area_id if device is not None else None
        area = areas.async_get_area(area_id) if area_id else None
        area_name = area.name if area is not None else None
        registry_name = entry.name if entry is not None else None
        # Сценарий и сцена видны модели по имени, но «включи вечер» угадывается только
        # если рядом с именем написано, что именно оно делает. Разбор — один раз здесь.
        details = ""
        if state.domain in ("script", "scene"):
            details = catalog.details(hass, state.entity_id)
        rows.append(
            {
                "entity_id": state.entity_id,
                "name": registry_name or state.attributes.get("friendly_name") or state.entity_id,
                "area": area_name,
                "voice_aliases": tuple(str(a) for a in (getattr(entry, "aliases", None) or ()) if isinstance(a, str)),
                "domain": state.domain,
                "state": state.state,
                "device_class": state.attributes.get("device_class"),
                "details": details,
                "used": _last_used(state),
            }
        )
    if filtered:
        # Один прибор — одна строка: дубли из двух интеграций модель путает по имени.
        rows = collapse_duplicates(rows, keep_set)
    result = [
        Entity(
            entity_id=row["entity_id"],
            name=row["name"],
            area=row["area"],
            domain=row["domain"],
            details=row.get("details") or "",
            voice_aliases=row.get("voice_aliases", ()),
        )
        for row in rows
    ]
    used = {row["entity_id"]: row.get("used") or 0.0 for row in rows}
    # Сценарии — по свежести запуска: давно не использованные уходят вниз списка.
    result.sort(
        key=lambda item: (
            DOMAIN_PRIORITY.get(item.domain, 9),
            -used.get(item.entity_id, 0.0) if item.domain == "script" else 0.0,
            item.area or "",
            item.entity_id,
        )
    )
    return result[:MAX_ENTITIES]
