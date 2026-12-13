"""Что делает сценарий или сцена: короткая подпись для модели.

Сценарий в Home Assistant — это последовательность вызовов служб, сцена — список
сущностей с целевыми значениями. Голосу нужна подпись в одну строку, например:

    «свет вкл: Свет кухня, Ночник; медиа: Google кухня»

Индекс строится один раз при прогреве (в `entities_of`) и живёт в `Entity.details`,
поэтому в момент разговора ничего не разбирается: сравнение идёт по готовой строке.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

MAX_STEPS = 4
MAX_NAMES = 3
MAX_LENGTH = 120

# Что делает служба, по-русски и коротко.
VERBS = {
    "light": "свет",
    "switch": "розетки",
    "climate": "климат",
    "cover": "шторы",
    "media_player": "медиа",
    "fan": "вентилятор",
    "vacuum": "пылесос",
    "lock": "замки",
    "valve": "клапан",
    "water_heater": "бойлер",
    "remote": "пульт",
    "camera": "камера",
    "scene": "сцена",
    "script": "сценарий",
    "input_boolean": "переключатель",
}
ACTIONS = {
    "turn_on": "вкл",
    "turn_off": "выкл",
    "toggle": "переключить",
    "open_cover": "открыть",
    "close_cover": "закрыть",
    "set_temperature": "температура",
    "set_hvac_mode": "режим",
    "media_play": "играть",
    "play_media": "видео",
    "media_pause": "пауза",
    "media_stop": "стоп",
    "volume_set": "громкость",
    "start": "старт",
    "close": "закрыть",
    "select_source": "источник",
}
# Служебное в подписи не нужно: задержки, уведомления, логи.
SKIP_DOMAINS = ("notify", "persistent_notification", "logbook", "system_log", "script", "automation")

NameOf = Callable[[str], str]


def _short(text: str, limit: int = MAX_LENGTH) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _names(entity_ids: Iterable[str], name_of: NameOf) -> str:
    """До трёх имён: длинный список модель всё равно не читает."""
    ids = [item for item in entity_ids if item]
    labels = []
    for item in ids[:MAX_NAMES]:
        label = name_of(item)
        labels.append(str(label) if label else item.split(".", 1)[-1].replace("_", " "))
    shown = ", ".join(labels)
    if len(ids) > MAX_NAMES:
        shown += f" и ещё {len(ids) - MAX_NAMES}"
    return shown


def _targets(step: dict[str, Any]) -> list[str]:
    """Куда бьёт шаг: entity_id, target.entity_id или area_id списком."""
    found: list[str] = []
    plain = step.get("entity_id")
    if isinstance(plain, str):
        found.append(plain)
    elif isinstance(plain, (list, tuple)):
        found.extend(str(item) for item in plain)
    target = step.get("target")
    if isinstance(target, dict):
        inner = target.get("entity_id")
        if isinstance(inner, str):
            found.append(inner)
        elif isinstance(inner, (list, tuple)):
            found.extend(str(item) for item in inner)
    return found


def _services(step: dict[str, Any]) -> list[str]:
    service = step.get("service") or step.get("action")
    if isinstance(service, str) and "." in service:
        return [service]
    return []


def _walk(steps: Any, depth: int = 0) -> list[dict[str, Any]]:
    """Развернуть sequence: шаги бывают и списками (параллельно, ветки)."""
    if depth > 3:
        return []
    result: list[dict[str, Any]] = []
    if isinstance(steps, dict):
        return [steps]
    if not isinstance(steps, (list, tuple)):
        return []
    for item in steps:
        if isinstance(item, dict):
            result.append(item)
        elif isinstance(item, (list, tuple)):
            result.extend(_walk(item, depth + 1))
        elif isinstance(item, str) and "." in item:
            result.append({"service": item})
    return result


def describe_steps(sequence: Any, name_of: NameOf) -> str:
    """Подпись последовательности вызовов: «свет вкл: Свет кухня; медиа: Google кухня»."""
    parts: list[str] = []
    for step in _walk(sequence):
        if len(parts) >= MAX_STEPS:
            break
        if step.get("delay") or step.get("wait_template") or step.get("condition"):
            continue
        for service in _services(step):
            domain, _, action = service.partition(".")
            if domain in SKIP_DOMAINS:
                continue
            verb = VERBS.get(domain)
            if verb is None:
                continue
            suffix = ACTIONS.get(action, "")
            head = f"{verb} {suffix}".strip()
            targets = _targets(step)
            if targets:
                parts.append(f"{head}: {_names(targets, name_of)}")
            elif action.startswith(("turn_on", "open", "start", "media_play", "playing")):
                parts.append(head)
    return _short("; ".join(parts))


def describe_targets(entity_ids: Sequence[str], name_of: NameOf) -> str:
    """Подпись сцены: сцены не говорят, что делают, — знаем только список сущностей."""
    if not entity_ids:
        return ""
    by_domain: dict[str, list[str]] = {}
    for entity_id in entity_ids:
        domain = entity_id.split(".", 1)[0]
        by_domain.setdefault(domain, []).append(entity_id)
    parts = []
    for domain, items in by_domain.items():
        verb = VERBS.get(domain)
        if verb is None:
            continue
        parts.append(f"{verb}: {_names(items, name_of)}")
        if len(parts) >= MAX_STEPS:
            break
    return _short("; ".join(parts))


def name_of(hass, entity_id: str) -> str:
    """Человеческое имя сущности, а если состояния нет — хвост entity_id."""
    state = hass.states.get(entity_id)
    if state is not None:
        name = state.attributes.get("friendly_name")
        if name:
            return str(name)
    return entity_id.split(".", 1)[-1].replace("_", " ")


def _script_sequence(hass, entity_id: str) -> Any:
    """Последовательность скрипта: у сущности script она лежит в raw_config.

    В Home Assistant `ScriptEntity` не держит готовую последовательность отдельным
    полем — только разобранный YAML (`raw_config`), из которого скрипт и собран.
    """
    components = hass.data.get("entity_components") or {}
    component = components.get("script")
    if component is None:
        return None
    entity = component.get_entity(entity_id)
    if entity is None:
        return None
    sequence = getattr(entity, "sequence", None)
    if sequence:
        return sequence
    raw = getattr(entity, "raw_config", None)
    if isinstance(raw, dict):
        return raw.get("sequence")
    return None


def target_ids(hass, entity_id: str) -> list[str]:
    """Какие сущности трогает сценарий или сцена — для проверки после запуска."""
    domain = entity_id.split(".", 1)[0]
    try:
        if domain == "script":
            sequence = _script_sequence(hass, entity_id)
            found: list[str] = []
            for step in _walk(sequence):
                found.extend(_targets(step))
            return found
        if domain == "scene":
            state = hass.states.get(entity_id)
            targets = (state.attributes.get("entity_id") if state is not None else None) or []
            return [str(item) for item in targets]
    except Exception:  # noqa: BLE001
        return []
    return []


def details(hass, entity_id: str) -> str:
    """Короткая подпись того, что делает сценарий или сцена. Ошибки не ломают прогрев."""
    domain = entity_id.split(".", 1)[0]
    try:
        if domain == "script":
            sequence = _script_sequence(hass, entity_id)
            return describe_steps(sequence, lambda item: name_of(hass, item))
        if domain == "scene":
            state = hass.states.get(entity_id)
            targets = (state.attributes.get("entity_id") if state is not None else None) or []
            return describe_targets([str(item) for item in targets], lambda item: name_of(hass, item))
    except Exception:  # noqa: BLE001 — подпись не стоит сломанного прогрева
        return ""
    return ""
