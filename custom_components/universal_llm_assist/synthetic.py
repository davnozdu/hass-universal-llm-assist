"""Фразы для обучения первого шага — из устройств самого пользователя.

Здесь нет ничего про конкретный дом: имена, комнаты и домены берутся из реестра Home
Assistant, а шаблоны фраз — из обычного русского языка. Поэтому плагин, поставленный
у другого человека, обучает свою модель на своём же доме и работает так же.

Фразы намеренно шумные: падежи, порядок слов, «пожалуйста», «ну», опечатки в глаголах —
иначе модель запоминает шаблон, а не язык.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from .fast_path import TRANSLIT
from .intents import Entity

ON = ("включи", "вруби", "зажги", "подсвети", "вклучи", "включи-ка")
OFF = ("выключи", "погаси", "потуши", "отключи", "выруби", "выклучи")
STATUS = ("что с", "как дела с", "покажи", "проверь", "статус")
FILL = (
    "",
    "",
    "",
    "пожалуйста",
    "ну",
    "слушай",
    "быстро",
    "сейчас",
    "давай",
    "будь добр",
    "короче",
    "плиз",
)
TAIL = ("", "", "сейчас", "пожалуйста", "быстро", "ну")
MEDIA = {
    "pause": ("поставь на паузу", "пауза", "плей или пауза"),
    "louder": ("громче", "прибавь громкости", "сделай громче"),
    "quieter": ("тише", "убавь громкость", "сделай тише"),
    "next": ("следующий трек", "переключи на следующий", "дальше"),
    "prev": ("предыдущий трек", "верни трек", "назад"),
}
MEASURE = {
    "temperature": ("температура", "температуру", "сколько градусов"),
    "humidity": ("влажность", "влажность воздуха"),
    "carbon_dioxide": ("углекислый газ", "co2"),
    "illuminance": ("освещённость", "освещенность"),
    "power": ("мощность",),
    "pressure": ("давление",),
}
# Слова, которые ничего не говорят о приборе: из имени их выкидываем.
# Только совсем общие слова: «ночник», «розетка», «вентилятор» — это уже приметы.
BORING = {
    "свет",
    "лампа",
    "лампы",
    "люстра",
    "освещение",
    "светильник",
    "датчик",
    "сенсор",
    "sensor",
    "switch",
    "light",
    "the",
    "и",
}
ACTIONS = {"light", "switch", "fan", "input_boolean", "humidifier", "cover", "climate"}
SINGLE = {"script", "scene", "button"}
VACUUM_ON = ("запусти", "включи", "начни", "старт")
VACUUM_OFF = ("останови", "выключи", "верни на базу", "отправь на базу")


def _clean(text: str) -> list[str]:
    return [word for word in str(text or "").lower().replace("-", " ").split() if word]


def prepositional(area: str) -> str:
    """«Гостиная» → «гостиной», «Кухня» → «кухне»: так говорят про комнату."""
    word = area.strip().lower()
    if word.endswith("ая"):
        return word[:-2] + "ой"
    if word.endswith("я"):
        return word[:-1] + "е"
    if word.endswith("а"):
        return word[:-1] + "е"
    return word


def _device_words(entity: Entity, area: str | None) -> list[str]:
    """Как прибор называют словами: имя без комнаты и без общих слов, иначе — из id."""
    room = set(_clean(area or ""))
    # «Ванная» и «ванна» — одно и то же слово для человека; сравниваем по первым буквам.
    room_marks = {word[:4] for word in room}
    words = [
        word
        for word in _clean(entity.name)
        if word not in room and word not in BORING and word[:4] not in room_marks
    ]
    if not words:
        parts = _clean(entity.entity_id.split(".", 1)[-1].replace("_", " "))
        words = [
            TRANSLIT.get(part, part)
            for part in parts
            if part not in BORING and not part.isdigit() and part not in room
        ]
    if not words:
        words = [entity.entity_id.split(".", 1)[-1]]
    return words


def _measure_of(entity: Entity) -> str | None:
    slug = entity.entity_id.lower()
    for key in MEASURE:
        if key in slug or key in entity.name.lower():
            return key
    return None


def phrases_for(
    entity: Entity,
    entities: Sequence[Entity],
    rng: random.Random,
    area_aliases: dict[str, str] | None = None,
) -> list[str]:
    """Список правдоподобных фраз, которые должны вести именно к этому прибору."""
    area = (entity.area or "").lower()
    words = _device_words(entity, entity.area)
    name = " ".join(words)
    twins = [
        item
        for item in entities
        if item.domain == entity.domain
        and item.entity_id != entity.entity_id
        and _device_words(item, item.area) == words
    ]
    ordinal = ""
    if twins:
        index = sorted([entity, *twins], key=lambda item: item.entity_id).index(entity)
        ordinal = {0: "первый", 1: "второй", 2: "третий"}.get(index, "")

    rooms: list[str] = []
    if area:
        rooms.append(prepositional(area))
        for alias_word, target_area in (area_aliases or {}).items():
            if target_area.strip().lower() == area:
                rooms.append(prepositional(alias_word))
    room = rooms[0] if rooms else ""
    prep = rng.choice(("в", "на")) if area else ""
    result: list[str] = []
    domain = entity.domain

    if domain in ACTIONS:
        for verb in (*ON, *OFF):
            for tail in TAIL:
                if rooms:
                    for rm in rooms:
                        result.append(f"{verb} {name} {prep} {rm} {tail}".strip())
                        result.append(f"{verb} {name} {rm} {tail}".strip())
                else:
                    result.append(f"{verb} {name} {tail}".strip())
        if area and ordinal:
            for verb in (*ON, *OFF):
                result.append(f"{verb} {ordinal} {name} {prep} {room}")
        if area:
            for verb in (*ON, *OFF):
                for rm in rooms:
                    result.append(f"{verb} {name.split()[0]} {prep} {rm}")
    elif domain == "vacuum":
        for verb in (*VACUUM_ON, *VACUUM_OFF):
            for target in ("пылесос", "робот пылесос", "уборку", name):
                if target:
                    result.append(f"{verb} {target}".strip())
    elif domain == "media_player":
        for verb in (*MEDIA["pause"], *MEDIA["louder"], *MEDIA["quieter"], *MEDIA["next"]):
            if rooms:
                for rm in rooms:
                    result.append(f"{verb} {name} {prep} {rm}")
            result.append(f"{verb} {name}")
    elif domain == "sensor":
        measure = _measure_of(entity)
        if measure and rooms:
            for word in MEASURE[measure]:
                for rm in rooms:
                    result.append(f"{word} {prep} {rm}")
                    result.append(f"какая {word} {prep} {rm}")
        if rooms:
            for rm in rooms:
                result.append(f"{name} {prep} {rm}")
        result.append(name)
    elif domain in SINGLE:
        for verb in ("включи", "запусти", "активируй", "нажми"):
            result.append(f"{verb} {name}")
            if rooms:
                for rm in rooms:
                    result.append(f"{verb} {name} {prep} {rm}")
    else:
        result.append(name)

    # Пользовательские голосовые алиасы из реестра Home Assistant (универсально для любого дома).
    for alias in getattr(entity, "voice_aliases", ()) or ():
        clean_alias = " ".join(_clean(alias))
        if not clean_alias:
            continue
        if domain in SINGLE:
            for verb in ("включи", "запусти"):
                result.append(f"{verb} {clean_alias}")
            result.append(clean_alias)
        elif domain == "vacuum":
            for verb in (*VACUUM_ON, *VACUUM_OFF):
                result.append(f"{verb} {clean_alias}")
        else:
            for verb in ("включи", "выключи"):
                result.append(f"{verb} {clean_alias}")

    return result


def build(
    entities: Sequence[Entity],
    seed: int = 0,
    per_entity: int = 18,
    area_aliases: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """(фраза, entity_id) — обучающая выборка под конкретный дом."""
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    for entity in entities:
        if entity.domain not in ACTIONS | SINGLE | {"sensor", "media_player", "vacuum"}:
            continue
        rows = phrases_for(entity, entities, rng, area_aliases=area_aliases)
        if not rows:
            continue
        rng.shuffle(rows)
        for phrase in rows[:per_entity]:
            fill = rng.choice(FILL)
            text = f"{fill} {phrase}".strip() if fill else phrase
            pairs.append((text, entity.entity_id))
    rng.shuffle(pairs)
    return pairs
