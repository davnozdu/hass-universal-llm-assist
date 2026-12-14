"""Промпт локальной модели (FunctionGemma) — одна функция и для обучения, и для работы.

Модель видит не entity_id, а короткие номера устройств: «7 light Свет зал (Зал)».
Отвечает она тоже номером — `{"entity_id":"7","service":"turn_on"}`, — а код
переводит номер обратно в настоящий entity_id. Так промпт вдвое короче (быстрее
на слабом процессоре), ответ короче, а придумать несуществующий прибор модель
не может: неизвестный номер просто не проходит проверку.

Генератор обучающих данных (`tools/gen_intent_data.py`) зовёт эту же функцию,
поэтому формат обучения и работы совпадает буква в букву.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Версия формата: меняется — нужна модель, обученная на новом формате.
PROMPT_VERSION = 5

# Что модель отвечает, если фраза не команда дому (или прибора нет).
NO_CALL = "Не команда."

# Короткое описание инструментов: имя и параметры. Значения перечислений даны
# прямо здесь — 270M-модель лучше держит их, когда видит список.
TOOLS: tuple[tuple[str, str], ...] = (
    (
        "set_device_state",
        "entity_id|entity_ids|area+domain, service=turn_on/turn_off/toggle/open/close/stop/"
        "start/pause/return_to_base/press/lock/unlock, delay_min",
    ),
    ("set_brightness", "entity_id|area, value 1-100 | step ±"),
    ("set_light_color", "entity_id|area, color=red/green/blue/white/yellow/orange/purple/cyan/pink/warm/neutral/cold"),
    ("set_device_value", "entity_id, value | step ±: температура, позиция штор %, скорость %, влажность %, громкость %"),
    ("set_mode", "entity_id, mode=cool/heat/auto/dry/fan_only"),
    ("get_device_status", "entity_id|entity_ids|area+domain, state=on/off"),
    ("media_control", "entity_id, action=play/pause/play_pause/stop/next/prev/volume_up/volume_down/mute/unmute"),
    ("run_script", "script_id"),
    ("activate_scene", "scene_id"),
)

# Порядок устройств в промпте: сначала то, чем управляют чаще.
DOMAIN_ORDER = {
    "light": 0, "switch": 1, "input_boolean": 1, "fan": 2, "humidifier": 2, "climate": 3,
    "water_heater": 3, "cover": 4, "valve": 4, "lock": 4, "vacuum": 5, "media_player": 5,
    "siren": 6, "button": 6, "sensor": 7, "binary_sensor": 7, "weather": 7, "scene": 8, "script": 9,
}

# Эти приборы попадают в промпт при любой фразе (их немного, а просят их свободными
# словами). Стоя сразу после заголовка, они вместе с ним образуют одинаковое начало
# промпта, и llama-server берёт его из кэша: на N5095 это половина времени ответа.
STABLE_DOMAINS = ("vacuum", "weather", "scene", "script")

# Ключи аргументов, в которых модель пишет номер прибора.
HANDLE_KEYS = ("entity_id", "script_id", "scene_id")


def tools_text() -> str:
    return "Инструменты: " + "; ".join(f"{name}({params})" for name, params in TOOLS) + "."


def _line(handle: str, entity: Any) -> str:
    name = " ".join(str(entity.name or "").split()) or entity.entity_id.split(".", 1)[-1].replace("_", " ")
    line = f"{handle} {entity.domain} {name}"
    area = getattr(entity, "area", None)
    if area and area.strip().lower() not in name.lower():
        line += f" ({area})"
    details = getattr(entity, "details", "") or ""
    if details:
        line += f": {details}"
    return line


def build(
    entities: Sequence[Any],
    area_aliases: Mapping[str, str] | None = None,
    *,
    all_areas: Sequence[str] | None = None,
    stable_first: bool = False,
) -> tuple[str, dict[str, str]]:
    """(system-промпт, {номер: entity_id}).

    `entities` — любые объекты с entity_id, name, area, domain (и необязательно details).
    Порядок стабильный: домен, зона, имя — тогда соседние запросы чаще делят
    начало промпта, и llama-server берёт его из кэша.
    """
    ordered = sorted(
        entities,
        key=lambda e: (
            0 if stable_first and e.domain in STABLE_DOMAINS else 1,
            DOMAIN_ORDER.get(e.domain, 9),
            (e.area or "").lower(),
            str(e.name).lower(),
            e.entity_id,
        ),
    )
    handles: dict[str, str] = {}
    lines: list[str] = []
    for index, entity in enumerate(ordered, start=1):
        handle = str(index)
        handles[handle] = entity.entity_id
        lines.append(_line(handle, entity))
    # Зоны всего дома, а не только выбранных приборов: тогда заголовок одинаков у всех фраз.
    areas = sorted(set(all_areas) if all_areas is not None else {e.area for e in ordered if e.area}, key=str.lower)
    by_area: dict[str, list[str]] = {}
    for alias, area in (area_aliases or {}).items():
        by_area.setdefault(area.strip().lower(), []).append(alias)
    zones = ["дом"]
    for area in areas:
        extra = by_area.get(area.strip().lower())
        zones.append(f"{area} ({', '.join(sorted(extra))})" if extra else area)
    system = "\n".join(
        [
            f"Ты управляешь умным домом: вызови инструмент или ответь «{NO_CALL}».",
            tools_text(),
            "Зоны: " + ", ".join(zones) + ".",
            "Устройства:",
            *lines,
        ]
    )
    return system, handles


def resolve(arguments: dict[str, Any], handles: Mapping[str, str]) -> dict[str, Any]:
    """Номера из ответа модели -> entity_id. Неизвестный номер остаётся как есть
    и дальше не проходит проверку (прибора с таким id нет)."""
    result = dict(arguments)
    for key in HANDLE_KEYS:
        value = result.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(int(value))
        if isinstance(value, str) and value.strip().rstrip(".") in handles:
            result[key] = handles[value.strip().rstrip(".")]
    many = result.get("entity_ids")
    if isinstance(many, list):
        result["entity_ids"] = [handles.get(str(item).strip(), str(item)) for item in many]
    return result
