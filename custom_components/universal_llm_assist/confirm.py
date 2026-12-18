"""Явное подтверждение команды: что считать отказом и как откатить сделанное.

Здесь только чистые функции — без Home Assistant и без сети, чтобы их можно было
проверять тестами и переиспользовать.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

AFFIRM_WORDS = frozenset({"да", "ага", "угу", "верно", "правильно", "точно", "хорошо", "окей", "ок"})
NEGATION_WORDS = frozenset(
    {"нет", "не", "то", "так", "это", "неправильно", "неверно", "отмена", "отмени", "стоп", "неверный"}
)
# Слова-связки, которые ничего не значат: «да, всё верно» = «да».
FILLERS = frozenset({"все", "это", "так", "оно", "та", "же", "ну", "пожалуйста", "спасибо"})


def _words(text: str) -> list[str]:
    cleaned = (
        str(text or "")
        .lower()
        .replace("ё", "е")
        .replace(",", " ")
        .replace(".", " ")
        .replace("!", " ")
        .replace("?", " ")
    )
    return [word for word in cleaned.split() if word]


def is_affirmation(text: str) -> bool:
    """«Да», «да, правильно», «верно» — ответ на «Верно?».

    Допускаются только эти формы: любая другая фраза — не ответ на вопрос.
    """
    words = [word for word in _words(text) if word not in FILLERS]
    if not words:
        return False
    if words[0] not in AFFIRM_WORDS:
        return False
    return all(word in AFFIRM_WORDS or word in FILLERS for word in words[1:])


def is_affirmation_start(text: str) -> bool:
    """«Да. Вот сейчас задумался» — человек подтвердил и продолжил говорить."""
    words = [word for word in _words(text) if word not in FILLERS]
    return bool(words) and words[0] in AFFIRM_WORDS


REFUSAL_WORDS = frozenset({"нет", "неверно", "неправильно", "отмена", "отмени", "стоп"})


def is_negation_start(text: str) -> bool:
    """«Нет, не надо» — отказ с продолжением фразы.

    Только явный отказ: «не», «так», «это» в начале — ещё не «нет».
    """
    words = [word for word in _words(text) if word not in FILLERS]
    return bool(words) and words[0] in REFUSAL_WORDS


def is_negation(text: str) -> bool:
    """«Нет», «нет, неправильно», «не то» — команда выполнилась неверно."""
    words = [word for word in _words(text) if word not in FILLERS]
    if not words:
        return False
    if words[0] not in NEGATION_WORDS:
        return False
    return all(word in NEGATION_WORDS or word in FILLERS for word in words[1:])


def snapshot_states(hass: Any, actions: Sequence[Any]) -> list[dict[str, Any]]:
    """Запомнить состояние приборов до вызова: без этого откат невозможен."""
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for action in actions:
        arguments = getattr(action, "arguments", {}) or {}
        ids: list[str] = []
        for key in ("entity_id", "entity_ids"):
            value = arguments.get(key)
            if isinstance(value, str):
                ids.append(value)
            elif isinstance(value, (list, tuple)):
                ids.extend(str(item) for item in value)
        for entity_id in ids:
            if entity_id in seen or "." not in entity_id:
                continue
            seen.add(entity_id)
            state = hass.states.get(entity_id)
            if state is None:
                continue
            result.append(
                {
                    "entity_id": entity_id,
                    "state": state.state,
                    "brightness": state.attributes.get("brightness"),
                    "volume": state.attributes.get("volume_level"),
                    "temperature": state.attributes.get("temperature"),
                }
            )
    return result


def rollback_calls(
    snapshot: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Обратные вызовы: включённое выключить, громкость и температуру — вернуть."""
    calls: list[tuple[str, str, dict[str, Any]]] = []
    for item in snapshot:
        entity_id = str(item.get("entity_id") or "")
        if "." not in entity_id:
            continue
        domain = entity_id.split(".", 1)[0]
        state = str(item.get("state") or "")
        base: dict[str, Any] = {"entity_id": entity_id}
        if domain in ("light", "switch", "fan", "humidifier", "input_boolean"):
            if state == "on":
                brightness = item.get("brightness")
                if isinstance(brightness, int) and domain == "light":
                    base["brightness"] = brightness
                calls.append((domain, "turn_on", base))
            elif state == "off":
                calls.append((domain, "turn_off", base))
        elif domain == "vacuum":
            if state == "cleaning":
                calls.append((domain, "start", base))
            elif state in ("docked", "idle", "returning"):
                calls.append((domain, "return_to_base", base))
            elif state == "paused":
                calls.append((domain, "pause", base))
        elif domain == "cover":
            if state in ("open", "opening"):
                calls.append((domain, "open_cover", base))
            elif state in ("closed", "closing"):
                calls.append((domain, "close_cover", base))
        elif domain == "media_player":
            volume = item.get("volume")
            if isinstance(volume, (int, float)):
                calls.append((domain, "volume_set", {**base, "volume_level": float(volume)}))
            if state == "playing":
                calls.append((domain, "media_play", base))
            elif state in ("paused", "idle"):
                calls.append((domain, "media_pause", base))
        elif domain == "climate":
            temperature = item.get("temperature")
            if isinstance(temperature, (int, float)):
                calls.append(
                    (domain, "set_temperature", {**base, "temperature": float(temperature)})
                )
    return calls


# Глаголы команд не определяют прибор: «включи ленту» и «включи свет» — разные приборы.
_VERB_STEMS = ("включ", "выключ", "запуст", "остан", "откро", "закро", "сдела", "поста", "погас", "потуш", "зажг")


def entity_ids_of(actions: Sequence[Any]) -> set[str]:
    """Приборы, на которые были направлены вызовы (пары «имя, аргументы» или объекты с arguments)."""
    found: set[str] = set()
    for action in actions:
        arguments = action[1] if isinstance(action, (tuple, list)) else getattr(action, "arguments", {})
        for key in ("entity_id", "entity_ids", "fallback_ids"):
            value = (arguments or {}).get(key)
            if isinstance(value, str):
                found.add(value)
            elif isinstance(value, (list, tuple)):
                found.update(str(item) for item in value)
    found.discard("all")
    return found


def phrase_stems(text: str) -> set[str]:
    """Основы слов фразы без глаголов команд: по ним узнаём «речь о том же приборе»."""
    return {
        word[:4]
        for word in _words(text)
        if len(word) >= 4 and not word.isdigit() and not word.startswith(_VERB_STEMS)
    }


def is_related(stems: set[str], text: str) -> bool:
    """Новая фраза говорит о том же, что отвергнутая: есть общая основа слова."""
    return bool(stems & phrase_stems(text))
