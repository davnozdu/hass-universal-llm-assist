"""FunctionGemma intent engine: turns a Russian phrase into Home Assistant service calls.

Everything here is either pure Python or plain Home Assistant objects, so the same code
feeds the conversation entity, the tests and the add-on smoke check. The language model
is never called anywhere but the local llama-server: `ensure_local_url` refuses anything
that is not loopback or the add-on host.
"""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Iterable, Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from .model_prompt import compact_calls

CALL_RE = re.compile(r"call:(\w+)(\{[^{}]*\})")
ESCAPE = "<escape>"


def _loose_dict(body: str) -> dict[str, Any]:
    """Parse the Gemma style `{entity_id:<escape>light.kitchen<escape>,service:<escape>turn_on<escape>}`."""
    text = body.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError("not a dict")
    result: dict[str, Any] = {}
    depth = 0
    chunk = ""
    parts: list[str] = []
    for char in text[1:-1]:
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(chunk)
            chunk = ""
            continue
        chunk += char
    parts.append(chunk)
    for part in parts:
        if ":" not in part:
            continue
        key, _, value = part.partition(":")
        key = key.strip().strip('"').strip("'")
        value = value.replace(ESCAPE, "").strip()
        if not key:
            continue
        if value.lower() in ("true", "false"):
            result[key] = value.lower() == "true"
            continue
        try:
            result[key] = json.loads(value)
            continue
        except json.JSONDecodeError:
            pass
        try:
            result[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            result[key] = float(value)
            continue
        except ValueError:
            pass
        result[key] = value.strip('"').strip("'")
    return result

DOMAINS = (
    "light", "switch", "climate", "cover", "media_player",
    "vacuum", "fan", "humidifier", "input_boolean", "button",
    "sensor", "script", "scene",
    "lock", "valve", "water_heater", "siren", "binary_sensor", "weather",
)

# Служебные датчики: заряд батарейки, уровень Wi-Fi, прошивка, аптайм, бэкапы.
# Голосом о них не спрашивают, а промпт они раздувают на треть и путают модель:
# «уровень pm2.5» уже уходил в батарейку часов.
JUNK_SENSOR_WORDS = (
    "battery", "charger", "charging", "rssi", "ssid", "signal", "wifi", "ip_address",
    "build", "firmware", "version", "uptime", "last_restart", "restart_reason",
    "connect_count", "free_memory", "memory_usage", "cpu_usage", "volume_used",
    "backup", "link", "latitude", "longitude", "zone", "platform", "updated",
    "scene_history", "message", "voltage", "water_check", "drive_state", "event_mode",
    "remaining_storage", "used_storage", "device_temperature",
    # русские имена датчиков устройства: «температура устройства», «время работы устройства»
    "ustroistva", "vremia_raboty", "water_check",
    # «batareia» — русская транслитерация в entity_id; «battery» её не ловит
    "batarei",
)


def is_service_sensor(entity_id: str) -> bool:
    """Датчик нужен модели, только если это измерение, а не служебное поле устройства."""
    name = entity_id.lower()
    return any(word in name for word in JUNK_SENSOR_WORDS)


CONTROLLABLE = (
    "light", "switch", "climate", "cover", "media_player",
    "vacuum", "fan", "humidifier", "input_boolean", "button",
    "lock", "valve", "water_heater", "siren",
)
SENSOR_KINDS = {
    "temperature": "temp", "humidity": "humidity", "carbon_dioxide": "co2",
    "illuminance": "lux", "pm25": "pm25",
}
# О дверях, протечке, дыме и движении спрашивают голосом: «открыта ли дверь».
BINARY_KINDS = (
    "door", "window", "opening", "garage_door", "moisture", "motion", "occupancy", "presence",
    "smoke", "gas", "carbon_monoxide",
)
# Табло транспорта: «когда приедет автобус». Название маршрута — не ответ, только время.
TRANSPORT_WORDS = ("departure", "odjezd", "next_bus", "next_tram", "next_train", "otpravlen", "avtobus", "tramva")


def is_transport_sensor(entity_id: str) -> bool:
    lowered = entity_id.lower()
    return any(word in lowered for word in TRANSPORT_WORDS) and "route" not in lowered
TEMP_UNITS = {"°C": "градуса", "°F": "градуса"}

# Служебные поля прибора (кнопки сброса, блокировки, настройки уведомлений) голосом
# не управляют: Home Assistant уже помечает их категориями config и diagnostic.
JUNK_CATEGORIES = ("config", "diagnostic")
# OwnTone — вывод своего музыкального сервера: каждый такой «плеер» дублирует
# настоящий телевизор или колонку, и модель путает их по имени комнаты.
DUPLICATE_ENTITY_PREFIXES = ("media_player.owntone_",)


JUNK_BUTTON_WORDS = (
    "reboot", "restart", "reset", "identify", "update", "firmware",
    "перезагруз", "сброс", "прошивк", "обновлен",
)


def usable_for_voice(
    *,
    entity_id: str,
    domain: str,
    category: str | None = None,
    device_class: str | None = None,
) -> bool:
    """Стоит ли показывать эту сущность модели.

    Голосом управляют приборами, а не настройками приборов: список из двух сотен
    строк модель разбирает дольше и путает похожие имена. Поэтому в промпт идут
    только управляемые приборы и датчики, о которых реально спрашивают.
    """
    if category in JUNK_CATEGORIES:
        return False
    if entity_id.startswith(DUPLICATE_ENTITY_PREFIXES):
        return False
    if domain == "sensor" and device_class not in SENSOR_KINDS and not is_transport_sensor(entity_id):
        return False
    if domain == "binary_sensor" and device_class not in BINARY_KINDS:
        return False
    if domain == "button":
        lowered = entity_id.lower()
        if any(word in lowered for word in JUNK_BUTTON_WORDS):
            return False
    return True


NUMBER_STATES = ("unavailable", "unknown")


def is_dead(state: str | None) -> bool:
    """Сущность без данных: спрашивать её бессмысленно."""
    return state in NUMBER_STATES


def collapse_duplicates(
    items: Sequence[dict[str, Any]], keep: AbstractSet[str] | None = None
) -> list[dict[str, Any]]:
    """Одна строка на прибор вместо нескольких с одинаковым смыслом.

    В доме один и тот же датчик приходит из двух интеграций: родной BLE и дубль от
    увлажнителя с тем же именем «Зал Температура». Модель по имени берёт первый
    попавшийся и попадает на выключенный. Из группы остаётся один: работающий, с
    самым коротким entity_id (он же «родной»). Группа для датчиков — комната плюс
    тип измерения (температура, влажность), для приборов — комната плюс имя.
    Сущности из выученных команд не выбрасываются никогда — иначе правило осиротеет.
    """
    keep = keep or frozenset()
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in items:
        if item["domain"] == "sensor":
            kind = str(item.get("device_class") or "")
        else:
            kind = item["name"].strip().lower()
        groups.setdefault((item["domain"], kind, item.get("area") or ""), []).append(item)

    result: list[dict[str, Any]] = []
    for group in groups.values():
        pinned = [item for item in group if item["entity_id"] in keep]
        if pinned:
            # Выученная команда держит свою сущность: дубли к ней не добавляем.
            result.extend(pinned)
            continue
        if len(group) == 1:
            result.extend(group)
            continue
        group.sort(key=lambda item: (is_dead(item.get("state")), len(item["entity_id"]), item["entity_id"]))
        result.append(group[0])
    return result

# Локальная модель вызывает инструменты, но не умеет говорить: на выполненную
# команду отвечаем коротко и честно, вместо сочинённой фразы.
SHORT_REPLY = "Выполнено локально."


def command_speech(name: str, text: str, short: bool = False) -> str:
    """Что сказать после выполненного вызова.

    Локальная модель умеет только вызывать инструменты, связную фразу она не сочинит —
    на команду довольно «Выполнено локально». Показания датчиков остаются как есть:
    «Спальня Влажность: 43 %» и есть ответ на вопрос.
    """
    if short and name != "get_device_status":
        return SHORT_REPLY
    return text

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "white": (255, 255, 255),
    "yellow": (255, 200, 0),
    "orange": (255, 120, 0),
    "purple": (150, 0, 255),
    "cyan": (0, 255, 255),
    "pink": (255, 105, 180),
}
WHITE: dict[str, int] = {"warm": 2200, "neutral": 4000, "cold": 6500}
SERVICES = {"turn_on": "turn_on", "turn_off": "turn_off", "toggle": "toggle"}
COVER_SERVICES = {"open": "open_cover", "close": "close_cover", "stop": "stop_cover"}
LOCK_SERVICES = {"lock": "lock", "unlock": "unlock", "open": "open"}
VALVE_SERVICES = {
    "open": "open_valve", "close": "close_valve", "stop": "stop_valve",
    "turn_on": "open_valve", "turn_off": "close_valve",
}
HVAC_MODES = ("cool", "heat", "auto", "dry", "fan_only", "heat_cool", "off")
VACUUM_SERVICES = {
    "turn_on": "start",
    "start": "start",
    "turn_off": "return_to_base",
    "return_to_base": "return_to_base",
    "stop": "stop",
    "pause": "pause",
}
BUTTON_SERVICES = {"turn_on": "press", "press": "press"}
MEDIA_SERVICES = {
    "play": "media_play",
    "pause": "media_pause",
    "stop": "media_stop",
    "mute": "volume_mute",
    "unmute": "volume_mute",
    "play_pause": "media_play_pause",
    "next": "media_next_track",
    "prev": "media_previous_track",
    "volume_up": "volume_up",
    "volume_down": "volume_down",
}


@dataclass(frozen=True)
class Entity:
    """A device the model is allowed to see."""

    entity_id: str
    name: str
    area: str | None
    domain: str
    # Что делает сценарий или сцена: «свет вкл: Свет кухня». Пусто у обычных устройств.
    details: str = ""
    voice_aliases: tuple[str, ...] = ()

    @property
    def kind(self) -> str:
        return self.domain


@dataclass
class Action:
    """One parsed function call."""

    name: str
    arguments: dict[str, Any]


def ensure_local_url(url: str) -> str:
    """Return the url if it can only be reached from this machine or the add-on network."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("empty host")
    if host in {"localhost", "127.0.0.1", "::1", "homeassistant", "local-llm", "supervisor"}:
        return url
    try:
        address = ipaddress.ip_address(host)
    except ValueError as err:
        raise ValueError(f"{host} is not a local address") from err
    if not address.is_loopback and not address.is_private:
        raise ValueError(f"{host} is not a local address")
    return url


def parse_calls(text: str) -> list[Action]:
    """Every call in the model answer, in order: short `name(7,turn_on)` (model v6+)
    and `call:name{...}` with JSON or Gemma escapes (older models, the cloud)."""
    found: list[tuple[int, str, dict[str, Any] | None]] = list(compact_calls(text))
    for match in CALL_RE.finditer(text or ""):
        body = match.group(2)
        arguments: dict[str, Any] | None
        try:
            parsed = json.loads(body)
            arguments = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            try:
                arguments = _loose_dict(body)
            except ValueError:
                arguments = None
        found.append((match.start(), match.group(1), arguments or None))
    return [Action(name, args) for _, name, args in sorted(found, key=lambda item: item[0]) if args]


def describe_entities(entities: Iterable[Entity]) -> str:
    """The device list the model grounds on: `name — entity_id`.

    У сценариев и сцен к имени добавляется подпись «что делает»: иначе модель
    выбирает их только по названию и путает близкие («вечер» и «вечер кино»).
    """
    parts = []
    for item in entities:
        line = f"{item.name} — {item.entity_id}"
        if item.details:
            line += f" ({item.details})"
        parts.append(line)
    return "; ".join(parts)


def area_names(entities: Iterable[Entity]) -> list[str]:
    """Areas plus `дом`, always present so the model can ask for the whole house."""
    areas = sorted({item.area for item in entities if item.area})
    return ["дом", *areas]


def split_by_domain(entities: Sequence[Entity]) -> tuple[list[Entity], list[Entity], list[Entity]]:
    """(devices, scripts, scenes)."""
    devices = [e for e in entities if e.domain in CONTROLLABLE or e.domain == "sensor"]
    scripts = [e for e in entities if e.domain == "script"]
    scenes = [e for e in entities if e.domain == "scene"]
    return devices, scripts, scenes


def system_prompt(
    entities: Sequence[Entity], area_aliases: dict[str, str] | None = None
) -> str:
    """The same wording the model was trained on."""
    devices, scripts, scenes = split_by_domain(entities)
    parts = [f"Ты — голосовой ассистент умного дома. Устройства: {describe_entities(devices)}."]
    by_area: dict[str, list[str]] = {}
    for alias, area in (area_aliases or {}).items():
        by_area.setdefault(area.strip().lower(), []).append(alias)
    zones = []
    for name in area_names(devices):
        extra = by_area.get(name.strip().lower())
        zones.append(f"{name} ({', '.join(extra)})" if extra else name)
    parts.append("Зоны: " + ", ".join(zones) + ".")
    if scripts:
        parts.append("Сценарии: " + describe_entities(scripts) + ".")
    if scenes:
        parts.append("Сцены: " + describe_entities(scenes) + ".")
    return " ".join(parts)


def tools_schema(entities: Sequence[Entity]) -> list[dict[str, Any]]:
    """Function schemas, narrowed to the entity ids that actually exist."""
    devices, scripts, scenes = split_by_domain(entities)
    ids = [e.entity_id for e in devices]
    areas = area_names(devices)
    functions: list[dict[str, Any]] = [
        {
            "name": "set_device_state",
            "description": "Включить, выключить, переключить прибор; открыть или закрыть шторы и ворота; запустить или вернуть на базу пылесос; нажать кнопку",
            "parameters": {
                "entity_id": ids + ["all", "last"],
                "area": areas,
                "domain": list(CONTROLLABLE),
                "service": ["turn_on", "turn_off", "toggle", "open", "close", "start", "stop", "pause", "return_to_base", "press"],
                "delay_min": "number",
            },
            "required": ["service"],
        },
        {
            "name": "set_brightness",
            "description": "Яркость света в процентах, шагом или отложенно",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "light"] + ["all", "last"],
                "area": areas,
                "value": "number",
                "step": "number",
                "delay_min": "number",
            },
            "required": [],
        },
        {
            "name": "set_light_color",
            "description": "Цвет или температура света",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "light"] + ["last"],
                "area": areas,
                "color": list(COLORS) + list(WHITE),
            },
            "required": ["color"],
        },
        {
            "name": "set_device_value",
            "description": "Температура кондиционера 16-30 или шаг, позиция штор 0-100 или шаг",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain in ("climate", "cover")],
                "value": "number",
                "step": "number",
            },
            "required": ["entity_id"],
        },
        {
            "name": "get_device_status",
            "description": "Состояние прибора, зоны, типа приборов или показания датчика",
            "parameters": {
                "entity_id": ids + ["all", "last"],
                "area": areas,
                "domain": [*CONTROLLABLE, "sensor"],
                "state": ["on", "off"],
            },
            "required": [],
        },
        {
            "name": "media_control",
            "description": "Громкость и воспроизведение",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "media_player"],
                "action": list(MEDIA_SERVICES),
            },
            "required": ["entity_id", "action"],
        },
    ]
    if scripts:
        functions.append(
            {
                "name": "run_script",
                "description": "Запустить сценарий (скрипт): последовательность действий",
                "parameters": {"script_id": [e.entity_id for e in scripts]},
                "required": ["script_id"],
            }
        )
    if scenes:
        functions.append(
            {
                "name": "activate_scene",
                "description": "Активировать сцену: сохранённый набор состояний приборов",
                "parameters": {"scene_id": [e.entity_id for e in scenes]},
                "required": ["scene_id"],
            }
        )
    return functions


def openai_tools(functions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """llama-server speaks the OpenAI tool format; json-schema is generated from our short form."""
    tools: list[dict[str, Any]] = []
    for function in functions:
        properties: dict[str, Any] = {}
        for key, spec in function["parameters"].items():
            if isinstance(spec, list):
                properties[key] = {"type": "string", "enum": spec}
            else:
                properties[key] = {"type": spec}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": function.get("required", []),
                    },
                },
            }
        )
    return tools


def brightness_from_step(current: int | None, step: float) -> int:
    """Relative dimming on top of the current level, clamped to 1..100."""
    base = 50 if current is None else current
    return max(1, min(100, round(base + step)))


def color_kwargs(color: str) -> dict[str, Any]:
    """Service payload for a colour name."""
    if color in COLORS:
        red, green, blue = COLORS[color]
        return {"rgb_color": [red, green, blue]}
    if color in WHITE:
        return {"color_temp_kelvin": WHITE[color]}
    raise ValueError(f"unknown colour: {color}")


NO_DATA = ("unavailable", "unknown", "none", "")


WEATHER_RU = {
    "clear-night": "ясно", "sunny": "солнечно", "cloudy": "облачно", "partlycloudy": "переменная облачность",
    "rainy": "дождь", "pouring": "ливень", "snowy": "снег", "snowy-rainy": "снег с дождём", "fog": "туман",
    "hail": "град", "lightning": "гроза", "lightning-rainy": "гроза с дождём", "windy": "ветрено",
    "windy-variant": "ветрено, облачно", "exceptional": "необычная погода",
}


def timestamp_speech(value: str) -> str:
    """«через 7 мин (12:31)» для времени отправления и подобных меток."""
    from datetime import datetime, timezone

    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if moment.tzinfo is None:
        return moment.strftime("%H:%M")
    minutes = round((moment - datetime.now(timezone.utc)).total_seconds() / 60)
    local = moment.astimezone().strftime("%H:%M")
    if 0 <= minutes <= 120:
        return f"через {minutes} мин ({local})"
    return local


def state_speech(state: Any) -> str:
    """Russian sentence for a single entity state."""
    name = state.name
    domain = state.domain
    unit = state.attributes.get("unit_of_measurement") or "" if state.attributes else ""
    if str(state.state).lower() in NO_DATA:
        # Устройство отвалилось: честно говорим об этом, а не читаем «unavailable %».
        if domain == "sensor":
            return f"{name}: сейчас нет данных."
        return f"{name}: сейчас недоступно."
    if domain == "weather":
        attrs = state.attributes or {}
        cond = WEATHER_RU.get(str(state.state), str(state.state))
        temp = attrs.get("temperature")
        unit = attrs.get("temperature_unit") or "°"
        return f"Погода: {cond}" + (f", {str(temp).replace('.', ',')} {unit}" if temp is not None else "")
    if domain == "sensor" and (state.attributes or {}).get("device_class") == "timestamp":
        return f"{name}: {timestamp_speech(str(state.state))}"
    if domain == "sensor":
        value = state.state.replace(".", ",")
        return f"{name}: {value} {unit}".strip()
    if domain == "binary_sensor":
        kind = (state.attributes or {}).get("device_class")
        on = state.state == "on"
        if kind in ("door", "window", "opening", "garage_door"):
            return f"{name}: {'открыто' if on else 'закрыто'}"
        if kind == "moisture":
            return f"{name}: {'протечка!' if on else 'сухо'}"
        if kind in ("smoke", "gas", "carbon_monoxide"):
            return f"{name}: {'тревога!' if on else 'норма'}"
        return f"{name}: {'есть' if on else 'нет'}"
    if domain == "lock":
        return f"{name}: {'заперто' if state.state == 'locked' else 'открыто'}"
    if domain == "valve":
        return f"{name}: {'открыт' if state.state == 'open' else 'закрыт'}"
    if domain == "climate":
        current = state.attributes.get("current_temperature")
        target = state.attributes.get("temperature")
        if current is not None:
            return f"{name}: сейчас {str(current).replace('.', ',')}, цель {str(target).replace('.', ',')}"
        return f"{name}: {state.state}"
    if domain == "cover":
        position = state.attributes.get("current_position")
        return f"{name}: {'открыто' if state.state == 'open' else 'закрыто'}" + (
            f", {position}%" if position is not None else ""
        )
    if domain == "vacuum":
        vac_map = {
            "cleaning": "убирает",
            "docked": "на базе",
            "returning": "возвращается на базу",
            "paused": "на паузе",
            "idle": "простаивает",
            "error": "ошибка",
        }
        return f"{name}: {vac_map.get(str(state.state).lower(), state.state)}"
    if domain == "light" and state.state == "on":
        brightness = state.attributes.get("brightness")
        if brightness:
            return f"{name}: включено, яркость {round(brightness / 255 * 100)}%"
        return f"{name}: включено"
    return f"{name}: {'включено' if state.state == 'on' else 'выключено'}"


def summarize_states(states: Sequence[Any]) -> str:
    """Short answer for zone or whole house queries."""
    if not states:
        return "Ничего не нашёл."
    on = [s for s in states if s.state == "on"]
    if not on:
        return "Всё выключено."
    names = [s.name for s in on[:5]]
    tail = f" и ещё {len(on) - 5}" if len(on) > 5 else ""
    return "Включено: " + ", ".join(names) + tail + "."


def pick_status_states(states: Sequence[Any], kind: str | None) -> list[Any]:
    """Narrow a list of states to on/off devices or to plain sensors."""
    if kind in ("on", "off"):
        return [s for s in states if s.state == kind]
    return list(states)
