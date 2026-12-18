"""Промпт локальной модели (FunctionGemma) — одна функция и для обучения, и для работы.

Модель видит не entity_id, а короткие номера устройств: «7 light Свет зал (Зал)».
Отвечает она тоже номером и коротко — `set_device_state(7,turn_on)`, — а код
переводит номер обратно в настоящий entity_id. Так промпт вдвое короче (быстрее
на слабом процессоре), ответ короче, а придумать несуществующий прибор модель
не может: неизвестный номер просто не проходит проверку.

Генератор обучающих данных (`tools/gen_intent_data.py`) зовёт эту же функцию,
поэтому формат обучения и работы совпадает буква в букву.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

# Версия формата: меняется — нужна модель, обученная на новом формате.
# 6: короткий ответ `name(7,turn_on)` вместо JSON (на N5095 каждый токен ответа ~45–60 мс).
PROMPT_VERSION = 6

# Какой промпт видит модель. Должен совпадать с тем, на чём она обучена.
#  "selected" — до 30 устройств, подобранных под фразу; кэшируется только начало промпта.
#  "full" — все устройства дома в постоянном порядке: промпт одинаков у любой фразы,
#           llama-server держит его в кэше целиком и читает только саму фразу.
PROMPT_STYLE = "selected"
# Дом больше этого — список под фразу и в стиле "full" (иначе первый запрос читает слишком долго).
FULL_HOUSE_MAX = 200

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


TOOL_NAMES = tuple(name for name, _ in TOOLS)

# Короткий ответ: первые аргументы по порядку без имён, остальные — key=value.
# set_device_state(7,turn_on) · set_device_state(7,turn_off,delay_min=20) ·
# set_device_state(area=дом,domain=light,service=turn_off) · set_brightness(5,step=-20)
SIGNATURES: dict[str, tuple[str, ...]] = {
    "set_device_state": ("entity_id", "service"),
    "set_brightness": ("entity_id", "value"),
    "set_light_color": ("entity_id", "color"),
    "set_device_value": ("entity_id", "value"),
    "set_mode": ("entity_id", "mode"),
    "get_device_status": ("entity_id",),
    "media_control": ("entity_id", "action"),
    "run_script": ("script_id",),
    "activate_scene": ("scene_id",),
}
CALL_START, CALL_END = "<start_function_call>", "<end_function_call>"
JSON_CALL_RE = re.compile(r"call:(\w+)(\{[^{}]*\})")
COMPACT_CALL_RE = re.compile(r"(?:call:)?(?<![\w.])(" + "|".join(TOOL_NAMES) + r")\(([^()]*)\)")
_COMPACT_HEAD_RE = re.compile(r"(?<!call:)(?<![\w.])(?:" + "|".join(TOOL_NAMES) + r")\(")
_KEYWORD_RE = re.compile(r"([a-z_]+)=(.*)", re.S)
_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?\d+\.\d+")
_BAD_CHARS = set(",()=|<>{}\"'\n")


def _compact_value(key: str, value: Any) -> str | None:
    """Значение для короткой записи или None, если его так не записать без потерь."""
    if key == "entity_ids":
        if not (isinstance(value, list) and value):
            return None
        items = [_compact_value("entity_id", item) for item in value]
        return None if None in items else "|".join(items)  # type: ignore[arg-type]
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    text = str(value)
    if not text or text != text.strip() or _BAD_CHARS & set(text):
        return None
    return text


def _parse_value(key: str, text: str) -> Any:
    if key == "entity_ids":
        return text.split("|")
    if key in HANDLE_KEYS:
        return text
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    return text


def decode_compact(name: str, inner: str) -> dict[str, Any] | None:
    """Аргументы из `name(...)` или None, если запись неправильная."""
    signature = SIGNATURES.get(name, ())
    arguments: dict[str, Any] = {}
    position = 0
    keyword_seen = False
    for raw in inner.split(","):
        part = raw.strip()
        if not part:
            return None
        match = _KEYWORD_RE.fullmatch(part)
        if match:
            key, text = match.group(1), match.group(2).strip()
            keyword_seen = True
        else:
            if keyword_seen or position >= len(signature):
                return None
            key, text = signature[position], part
            position += 1
        if not text or key in arguments:
            return None
        arguments[key] = _parse_value(key, text)
    return arguments or None


def encode_call(name: str, arguments: Mapping[str, Any]) -> str:
    """Один вызов в ответе модели: коротко, если это разбирается обратно без потерь, иначе JSON."""
    signature = SIGNATURES.get(name)
    if signature is not None and arguments:
        rest = dict(arguments)
        parts: list[str | None] = []
        for key in signature:
            if key not in rest:
                break
            parts.append(_compact_value(key, rest.pop(key)))
        for key in sorted(rest):
            value = _compact_value(key, rest[key])
            parts.append(None if value is None else f"{key}={value}")
        if None not in parts:
            inner = ",".join(parts)  # type: ignore[arg-type]
            if decode_compact(name, inner) == dict(arguments):
                return f"{CALL_START}{name}({inner}){CALL_END}"
    body = json.dumps(dict(arguments), ensure_ascii=False, separators=(",", ":"))
    return f"{CALL_START}call:{name}{body}{CALL_END}"


def answer_text(calls: Sequence[tuple[str, Mapping[str, Any]]]) -> str:
    """Весь ответ модели, как его учат: вызовы подряд или «Не команда.»."""
    if not calls:
        return NO_CALL + "<end_of_turn>"
    return "".join(encode_call(name, args) for name, args in calls) + "<end_of_turn>"


def compact_calls(text: str) -> list[tuple[int, str, dict[str, Any] | None]]:
    """(позиция, имя, аргументы или None) для каждого короткого вызова в тексте."""
    return [(m.start(), m.group(1), decode_compact(m.group(1), m.group(2))) for m in COMPACT_CALL_RE.finditer(text or "")]


def count_call_markers(text: str) -> int:
    """Сколько вызовов модель начала писать — с ним сверяют число разобранных,
    чтобы недописанный или испорченный вызов не прошёл молча."""
    text = text or ""
    if CALL_START in text:
        return text.count(CALL_START)
    return text.count("call:") + len(_COMPACT_HEAD_RE.findall(text))


def parse_answer(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Все вызовы из ответа модели по порядку: и короткие, и JSON (старые модели)."""
    found: list[tuple[int, str, dict[str, Any] | None]] = list(compact_calls(text))
    for match in JSON_CALL_RE.finditer(text or ""):
        try:
            parsed = json.loads(match.group(2))
        except json.JSONDecodeError:
            parsed = None
        found.append((match.start(), match.group(1), parsed if isinstance(parsed, dict) and parsed else None))
    return [(name, args) for _, name, args in sorted(found, key=lambda item: item[0]) if args]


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
