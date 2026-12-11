"""Явное подтверждение команды: что считать отказом и как откатить сделанное.

Здесь только чистые функции — без Home Assistant и без сети, чтобы их можно было
проверять тестами и переиспользовать.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

NEGATIONS = (
    "нет",
    "не то",
    "не так",
    "неправильно",
    "неверно",
    "не надо",
    "не это",
    "отмена",
    "отмени",
    "стоп",
)


AFFIRMATIONS = ("да", "ага", "верно", "правильно", "точно", "хорошо", "окей")


def is_affirmation(text: str) -> bool:
    """Короткое «да» в ответ на «верно?»."""
    lowered = " ".join(str(text or "").lower().replace("ё", "е").split())
    lowered = lowered.strip(" .,!?…—-")
    if not lowered:
        return False
    # Короткие слова — только целиком («да», но не «да нет»), длинные — можно с хвостом.
    return any(
        lowered == item or (len(item) >= 5 and lowered.startswith(item + " "))
        for item in AFFIRMATIONS
    )


def is_negation(text: str) -> bool:
    """«Нет», «не то», «отмени» — команда выполнилась неправильно."""
    lowered = " ".join(str(text or "").lower().replace("ё", "е").split())
    lowered = lowered.strip(" .,!?…—-")
    if not lowered:
        return False
    return any(lowered == item or lowered.startswith(item + " ") for item in NEGATIONS)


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
        if domain in ("light", "switch", "fan", "input_boolean"):
            if state == "on":
                brightness = item.get("brightness")
                if isinstance(brightness, int) and domain == "light":
                    base["brightness"] = brightness
                calls.append((domain, "turn_on", base))
            else:
                calls.append((domain, "turn_off", base))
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
