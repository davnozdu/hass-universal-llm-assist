"""Conversation agent for Ollama Cloud, DeepSeek, Groq, and Gemini."""

from dataclasses import replace
import logging
import time
from typing import Literal

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, CONF_PROMPT, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers import area_registry as area_helper
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers import llm
from homeassistant.exceptions import HomeAssistantError

from .client import assistant_content, completion_messages, completion_tools, request_completion
from .const import (
    CONF_LOCAL_FALLBACK,
    CONF_LOCAL_FALLBACK_ENTRY,
    CONF_CONFIRM_WINDOW,
    CONF_LOCAL_CONFIRM,
    CONF_LOCAL_FAST,
    CONF_LOCAL_FILTER,
    CONF_AREA_ALIASES,
    CONF_LOCAL_MODEL_ENABLED,
    CONF_LOCAL_MODEL,
    CONF_LOCAL_TIMEOUT,
    CONF_BASE_URL,
    CONF_CONTROL,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_TEMPERATURE,
    CONF_THINK,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DOMAIN,
)
from .const import (
    CONF_LOCAL_BUDGET,
    CONFIRM_WINDOW,
    LOCAL_BUDGET,
    LOCAL_MODEL_NAME,
    LOCAL_PROVIDER,
    LOCAL_TIMEOUT,
)
from .budget import clamp_budget
from .fast_path import parse_area_aliases
from .history import HistoryLog
from .intent_agent import IntentSettings, LocalIntentHandler
from .settings import merged_settings
from . import local_llama

LOGGER = logging.getLogger(__name__)
MAX_TOOL_ITERATIONS = 8


def escalation_settings(
    hass: HomeAssistant, entry: ConfigEntry, settings: dict
) -> dict | None:
    """Settings of the cloud agent that takes over when the local model is unsure.

    Escalation is opt-in: without the switch, or without a configured cloud entry with a
    key, the local agent simply answers that it did not understand.
    """
    if not settings.get(CONF_LOCAL_FALLBACK):
        return None
    target_id = settings.get(CONF_LOCAL_FALLBACK_ENTRY)
    if not target_id or target_id == entry.entry_id:
        return None
    target = hass.config_entries.async_get_entry(target_id)
    if target is None or target.domain != DOMAIN or target.disabled_by is not None:
        return None
    merged = merged_settings(target.data, target.options)
    if merged.get(CONF_PROVIDER) in (None, LOCAL_PROVIDER) or not merged.get(CONF_API_KEY):
        return None
    return merged


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Create one Assist agent for this provider entry."""
    async_add_entities([UniversalLLMConversation(entry)])


# Обработчик на запись интеграции: в нём память диалога, и она должна переживать
# отдельные фразы. Рядом — настройки, при которых он собран.
_LOCAL_HANDLERS: dict[str, tuple["LocalIntentHandler", tuple]] = {}


def area_alias_map(hass: HomeAssistant) -> dict[str, str]:
    """Синонимы комнат из реестра зон Home Assistant: «зал» -> «Гостиная».

    Синоним зоны человек заводит один раз в интерфейсе HA, и голос понимает его без
    отдельной настройки интеграции. Настройка «Синонимы комнат» остаётся для слов,
    которых в реестре нет.
    """
    aliases: dict[str, str] = {}
    for area in area_helper.async_get(hass).async_list_areas():
        for alias in getattr(area, "aliases", None) or ():
            word = str(alias).strip().lower().replace("ё", "е")
            if len(word) >= 3:
                aliases[word] = area.name
    return aliases


class UniversalLLMConversation(
    conversation.ConversationEntity, conversation.AbstractConversationAgent
):
    """Use a selected model as an Assist conversation agent."""

    def __init__(self, entry: ConfigEntry) -> None:
        self.entry = entry
        self._attr_name = entry.title
        self._attr_unique_id = entry.entry_id
        if entry.options.get(CONF_CONTROL, True):
            self._attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    async def async_will_remove_from_hass(self) -> None:
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        # Любое исключение здесь раньше уходило в Assist как ошибка пайплайна —
        # колонка показывала красное кольцо вместо ответа. Теперь оно логируется
        # целиком, а человек слышит короткую фразу.
        started = time.monotonic()
        LOGGER.debug("запрос: «%s»", user_input.text)
        try:
            result = await self._async_handle_text(user_input, chat_log)
        except Exception:  # noqa: BLE001 - обработчик не должен ронять пайплайн
            LOGGER.exception("сбой обработки запроса «%s»", user_input.text)
            response = intent_helper.IntentResponse(language=user_input.language)
            response.async_set_speech("Что-то сломалось, повтори ещё раз.")
            return conversation.ConversationResult(
                response=response,
                conversation_id=user_input.conversation_id,
                continue_conversation=False,
            )
        LOGGER.debug(
            "ответ за %.2f с: «%s», продолжаем: %s",
            time.monotonic() - started,
            result.response.speech.get("plain", {}).get("speech", ""),
            result.continue_conversation,
        )
        return result

    async def _async_handle_text(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        settings = merged_settings(self.entry.data, self.entry.options)

        if settings.get(CONF_PROVIDER) == LOCAL_PROVIDER:
            # The local model speaks its own call format and needs no chat log tools.
            from . import async_get_learned, async_save_learned  # локальный импорт без циклов

            # Обработчик живёт вместе с сущностью: в нём память диалога («второй»,
            # «включи его ещё раз»). Новый экземпляр на каждую фразу эту память терял.
            server = local_llama(self.hass, self.entry.entry_id)
            key = (
                str(settings.get(CONF_LOCAL_MODEL, LOCAL_MODEL_NAME)),
                int(settings.get(CONF_LOCAL_TIMEOUT, LOCAL_TIMEOUT)),
                bool(settings.get(CONF_LOCAL_FAST, True)),
                bool(settings.get(CONF_LOCAL_MODEL_ENABLED, True)),
                clamp_budget(settings.get(CONF_LOCAL_BUDGET, LOCAL_BUDGET)),
                bool(settings.get(CONF_LOCAL_CONFIRM, True)),
                float(settings.get(CONF_CONFIRM_WINDOW, CONFIRM_WINDOW)),
                bool(settings.get(CONF_LOCAL_FILTER, True)),
                str(settings.get(CONF_AREA_ALIASES, "") or ""),
                server,
                area_alias_map(self.hass),
            )
            cached = _LOCAL_HANDLERS.get(self.entry.entry_id)
            handler = cached[0] if cached and cached[1] == key else None
            if handler is None:
                handler = LocalIntentHandler(
                    self.hass,
                    server,
                    IntentSettings(
                        model=key[0],
                        timeout=key[1],
                        fast=key[2],
                        model_enabled=key[3],
                        budget=key[4],
                        confirm=key[5],
                        confirm_window=key[6],
                        filtered=key[7],
                        area_aliases={
                            **key[10],
                            **parse_area_aliases(key[8]),
                        },
                    ),
                    learned=await async_get_learned(self.hass),
                    on_learned=lambda: async_save_learned(self.hass),
                    history=HistoryLog(self.hass.config.path("universal_llm_assist_history")),
                )
                _LOCAL_HANDLERS[self.entry.entry_id] = (handler, key)
            else:
                handler.refresh_learned(await async_get_learned(self.hass))
            if not user_input.conversation_id:
                user_input = replace(user_input, conversation_id=chat_log.conversation_id)
            local_result = await handler.async_handle(user_input)
            if local_result is not None:
                return local_result
            escalation = escalation_settings(self.hass, self.entry, settings)
            if escalation is None:
                response = intent_helper.IntentResponse(language=user_input.language)
                response.async_set_speech("Не понял команду.")
                return conversation.ConversationResult(
                    response=response,
                    conversation_id=user_input.conversation_id,
                    continue_conversation=False,
                )
            LOGGER.debug("local model is unsure, escalating to %s", escalation.get(CONF_PROVIDER))
            before = handler.controllable_states()
            result = await self._async_cloud(user_input, chat_log, escalation)
            await handler.async_note_escalation(user_input, before, result)
            return result
        # Облачная запись отвечает сама: без этой ветки обработчик возвращал None,
        # и HTTP-API разговора падал с 500 вместо ответа.
        return await self._async_cloud(user_input, chat_log, settings)


    def _async_cloud_failure(
        self,
        user_input: conversation.ConversationInput,
        err: Exception,
    ) -> conversation.ConversationResult:
        """Провайдер отказал: говорим причину человеческим языком, без трассировки в ответе."""
        LOGGER.warning("облачная модель отказала: %s", err)
        text = str(err)
        if "429" in text:
            speech = "Облачная модель упёрлась в лимит запросов. Локально я это не разобрал."
        elif "401" in text or "403" in text:
            speech = "Облачную модель не пускают: проверь ключ доступа."
        elif "404" in text:
            speech = "Облачная модель не найдена: проверь название модели."
        else:
            speech = "Облачная модель не ответила. Повтори ещё раз."
        response = intent_helper.IntentResponse(language=user_input.language)
        response.async_set_speech(speech)
        return conversation.ConversationResult(
            response=response,
            conversation_id=user_input.conversation_id,
            continue_conversation=False,
        )

    async def _async_cloud(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        settings: dict,
    ) -> conversation.ConversationResult:
        """Обычный путь: облачная модель с инструментами Home Assistant."""
        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                llm.LLM_API_ASSIST if settings.get(CONF_CONTROL, True) else None,
                settings.get(CONF_PROMPT, DEFAULT_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        for _ in range(MAX_TOOL_ITERATIONS):
            try:
                message = await request_completion(
                    self.hass,
                    settings[CONF_PROVIDER],
                    settings[CONF_BASE_URL],
                    settings[CONF_API_KEY],
                    settings[CONF_MODEL],
                    completion_messages(chat_log),
                    completion_tools(chat_log),
                    thinking=settings.get(CONF_THINK, False),
                    temperature=settings.get(
                        CONF_TEMPERATURE,
                        1.0 if settings[CONF_PROVIDER] == "gemini" else 0.7,
                    ),
                    max_tokens=settings.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
                )
            except HomeAssistantError as err:
                return self._async_cloud_failure(user_input, err)
            content = assistant_content(self.entity_id, message)
            async for _ in chat_log.async_add_assistant_content(content):
                pass
            if not content.tool_calls:
                return conversation.async_get_result_from_chat_log(user_input, chat_log)

        raise HomeAssistantError("The model called too many tools")
