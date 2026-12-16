"""Мгновенный разбор простых команд без модели.

Идея: половина фраз — это шаблон («выключи свет в зале», «громче», «какая
температура в спальне»). Такие выполняем сразу, детерминированно, за микросекунды.
Модель спрашиваем только если шаблон не сработал — она и так наша страховка
на свободные формулировки.
"""

from __future__ import annotations

import difflib
import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from .intents import Action, Entity, is_transport_sensor
from .selector import selector as statistical_selector

LOGGER = logging.getLogger(__name__)

# Латиница из entity_id -> русские слова, которые люди реально произносят.
TRANSLIT = {
    "zal": "зал",
    "zale": "зал",
    "spalnia": "спальня",
    "spalne": "спальня",
    "spalnya": "спальня",
    "kukhnia": "кухня",
    "kuhne": "кухня",
    "vanna": "ванная",
    "vanne": "ванная",
    "koridor": "коридор",
    "koridore": "коридор",
    "tualet": "туалет",
    "tualete": "туалет",
    "svet": "свет",
    "televizor": "телевизор",
    "pristavka": "приставка",
    "rozetka": "розетка",
    "fountain": "фонтан",
    "sterilization": "стерилизатор",
    "fan": "вентилятор",
    "humidifier": "увлажнитель",
    "vacuum": "пылесос",
    "cleaner": "пылесос",
    "robot": "робот",
    "sweep": "уборка",
    "clean": "уборка",
    "cleaning": "уборка",
    "nightlight": "ночник",
    "google": "колонка",
    "sony": "сони",
    "ambilight": "амбилайт",
    "led": "подсветка",
    "ring": "кольцо",
    "power": "питание",
}

ON_WORDS = (
    "включи", "включ", "вклю", "вруби", "вруб", "зажги", "зажг", "открой",
    "подсвети", "подсвет", "подсв", "уключи", "вкючи", "включите",
    "запусти", "запустить", "запускай", "начни", "начать", "старт", "стартуй", "нажми", "нажать",
)
OFF_WORDS = (
    "выключи", "выключ", "выкл", "выклю", "погаси", "погас", "отключи", "отключ",
    "выруби", "выруб", "потуши", "потуш", "выкючи", "выключите", "закрой", "гаси",
    "останови", "остановить", "прекрати", "верни на базу", "на базу",
)
TOGGLE_WORDS = ("переключи", "переверни", "туда-сюда", "туда сюда", "смени состояние")
STATUS_WORDS = ("включен", "включён", "горит", "работает", "статус", "состояние", "что с",
                "как дела", "как делишки", "проверь", "покажи", "скажи", "глянь", "показывает")
UP_WORDS = ("ярче", "поярче", "прибавь", "добавь")
DOWN_WORDS = ("тусклее", "потемнее", "убавь", "уменьши")
ALL_LIGHT = ("весь свет", "все светильники", "все лампы", "свет везде", "свет во всем", "весь свет в доме",
             "свет во всем доме", "все освещение", "вся иллюминация")
MEDIA_WORDS = {
    "громче": ("volume_up", ("прибавь", "увеличь", "сделай", "погромче")),
    "тише": ("volume_down", ("убавь", "уменьши", "сделай", "потише")),
    "пауза": ("play_pause", ("поставь", "на", "сделай")),
    "следующий": ("next", ("трек", "песню", "переключи", "дальше")),
    "предыдущий": ("prev", ("трек", "песню", "верни", "назад")),
}

# Синонимы медиа: люди говорят «приостанови», «продолжи», «дальше».
MEDIA_ACTIONS = {
    "play_pause": ("пауза", "паузу", "плей или пауза", "приостанови", "приостановить", "продолжи", "продолжай",
                   "сними с паузы", "плей", "воспроизведение", "стоп старт"),
    "volume_up": ("громче", "погромче", "прибавь звук", "прибавь громкост", "увеличь звук",
                  "увеличь громкост", "громкости",
                  "увеличь громкость"),
    "volume_down": ("тише", "потише", "убавь звук", "убавь громкост", "уменьши звук",
                    "сбавь громкост",
                    "уменьши громкость", "сбавь громкость"),
    "next": ("следующий", "следующую", "дальше", "вперед", "вперёд", "переключи трек", "переключи песню"),
    "prev": ("предыдущий", "предыдущую", "назад трек", "верни трек", "верни песню", "назад"),
}

COLORS = {
    "красн": "red", "зелен": "green", "синий": "blue", "син": "blue",
    "бел": "white", "желт": "yellow", "фиолет": "purple", "оранж": "orange",
}

SCRIPT_VERBS = ("запусти", "выполни", "вруби", "поставь", "переключи на", "включи сценарий")
NUMBERS = {
    "десять": 10, "пятнадцать": 15, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "пять": 5, "ноль": 0,
}


def normalize(text: str) -> str:
    """Нижний регистр, ё→е, без пунктуации, одиночные пробелы."""
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_UNITS = {"ноль": 0, "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
          "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
          "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
          "восемнадцать": 18, "девятнадцать": 19}
_TENS = {"двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
         "восемьдесят": 80, "девяносто": 90}
_NUMBER_WORDS = {**_UNITS, **_TENS, "сто": 100}


def parse_number(words: Sequence[str], start: int) -> tuple[int | None, int]:
    """Число из цифр или слов («двадцать пять») с позиции start -> (значение, позиция после)."""
    if start >= len(words):
        return None, start
    digits = re.fullmatch(r"(\d{1,4})%?", words[start])
    if digits:
        return int(digits.group(1)), start + 1
    total, previous, index = 0, None, start
    while index < len(words) and words[index] in _NUMBER_WORDS:
        value = _NUMBER_WORDS[words[index]]
        if previous is not None and not (
            (previous == 100 and value < 100) or (previous in _TENS.values() and 0 < value < 10)
        ):
            return None, start
        total += value
        previous = value
        index += 1
    return (total, index) if index > start else (None, start)


def number_from(text: str, default: int | None = None) -> int | None:
    """«тридцать», «двадцать пять», «30%» -> число (целыми словами, а не подстроками)."""
    words = normalize(text).split()
    for index in range(len(words)):
        value, _ = parse_number(words, index)
        if value is not None:
            return value
    return default


# Как люди называют устройства, если в entity_id этого слова нет.
EXTRA_ALIASES = {
    "nightlight": ["ночная лампа", "ночник"],
    "tv_pristavka": ["приставка", "тв приставка", "ми бокс", "коробка"],
    "televizor": ["телик", "тв", "телевизор", "экран"],
    "google_nest": ["колонка", "гугл", "колонка в зале"],
    "spalnia_google": ["колонка в спальне", "гугл в спальне"],
    "magichome": ["лента", "подсветка", "цветная лента"],
    "fountain": ["фонтан", "насос"],
    "ikea": ["вентилятор", "айкеа"],
    "humidifier": ["увлажнитель"],
    "temperature": ["температура", "градусы", "тепло"],
    "humidity": ["влажность"],
    "sterilization": ["стерилизатор"],
    "rozetka": ["розетка", "розетку"],
    "google_zal": ["москва 24", "россия 1"],
    "ceiling": ["люстра", "люстру", "потолок", "верхний свет"],
    "sunrise": ["рассвет"],
    "rice": ["рис"],
    "vacuum": ["пылесос", "робот пылесос", "уборка", "уборку"],
    "robot_cleaner": ["пылесос", "робот пылесос", "уборка", "уборку"],
    "start_sweep": ["уборка", "уборку", "пылесос"],
}


# Слова, которые не выделяют конкретный прибор: по одному «свет» нельзя понять, какая лампа.
GENERIC = {"свет", "лампа", "лампы", "люстра", "освещение", "светильник"}

# Просьба про свет: человек говорит «лампа» и «свет» об одном и том же.
LIGHT_SYNONYMS = frozenset(
    {"свет", "лампа", "лампу", "лампы", "лампой", "лампочка", "лампочку", "освещение"}
)



@lru_cache(maxsize=2048)
def aliases(entity: Entity) -> tuple[str, ...]:
    """Все слова, по которым человек может назвать это устройство."""
    words: list[str] = []
    if entity.name:
        words.append(normalize(entity.name))
    words.extend(normalize(alias) for alias in entity.voice_aliases)
    slug = entity.entity_id.split(".", 1)[1]
    for token in re.split(r"[_0-9]+", slug):
        if not token or token in ("unknown", "home", "assistant", "voice"):
            continue
        word = TRANSLIT.get(token, token)
        if word in GENERIC:
            continue
        words.append(word)
    for key, extra in EXTRA_ALIASES.items():
        if key in slug:
            # Общие слова («лампа», «свет») не выделяют прибор: их отбрасываем.
            words.extend(word for word in extra if normalize(word) not in GENERIC)
    if entity.domain == "vacuum":
        words.extend(("пылесос", "робот пылесос", "уборка", "уборку"))
    if entity.area:
        # Комната как отдельное слово + домен: «кухня light». `explains` смотрит слова
        # по отдельности, поэтому «в кухне» находится, а счёт не раздувается.
        words.append(f"{normalize(entity.area)} {entity.domain}")
    seen: list[str] = []
    for word in words:
        clean = normalize(word)
        if len(clean) > 2 and clean not in seen:
            seen.append(clean)
    return tuple(seen)


def stem(word: str) -> str:
    """Отрезает окончание: «спальня», «спальне», «спальни» дают один корень."""
    return word[:-2] if len(word) > 4 else word


def word_hit(alias_word: str, phrase_words: set[str]) -> bool:
    """Слово названия совпало с каким-то словом фразы (по корню или с допуском на ошибку ASR)."""
    if len(alias_word) < 3:
        return alias_word in phrase_words
    # «лампа», «свет», «освещение» — одно и то же просьба: «включи лампу в зале»
    # должно попадать в «Свет в зале», а не в «Зал» из реестра.
    if alias_word in LIGHT_SYNONYMS and phrase_words & LIGHT_SYNONYMS:
        return True
    root = stem(alias_word)
    if any(word == alias_word or word.startswith(root) for word in phrase_words):
        return True
    # Допуск на ошибки распознавания речи (75-80% совпадения букв) для длинных слов.
    if len(alias_word) >= 5:
        for word in phrase_words:
            if len(word) >= 5 and difflib.SequenceMatcher(None, alias_word, word).ratio() >= 0.80:
                return True
    return False


def score(entity: Entity, phrase: str) -> int:
    """Сколько символов названия устройства совпало; длиннее — точнее."""
    phrase_words = set(phrase.split())
    best = 0
    for alias in aliases(entity):
        if alias in phrase:
            best = max(best, len(alias) + 4)
            continue
        words = alias.split()
        if words and all(word_hit(word, phrase_words) for word in words):
            best = max(best, len(alias))
    return best


# Предлоги, после которых человек называет место: «свет в зале», «ночник на кухне».
# (Имя отличается от PLACE_PREPS ниже: там предлоги с пробелами, для поиска подстрокой.)
PLACE_PREPOSITIONS = frozenset({"в", "во", "на"})

# После предлога стоит не комната: «на паузу», «на следующий», «на 30 процентов».
PLACE_STOP = frozenset(
    {
        "паузу", "пауза", "громкость", "громкости", "звук", "яркость", "процент", "процентов",
        "минуту", "минут", "следующий", "следующую", "предыдущий", "предыдущую", "тв", "свет",
        "полную", "половину", "базу", "база", "зарядку", "зарядка", "станцию",
    }
)
# Слова, которые ничего не говорят о приборе: их не требуем объяснить.
FILLER = frozenset(
    {
        "плиз", "пожалуйста", "будь", "добр", "сейчас", "ну", "ээ", "короче", "быстро",
        "что", "с", "как", "дела", "мне", "не", "нужно", "чтобы", "а", "эй", "так",
        "слушай", "давай", "уже", "это", "мне", "все", "весь", "всю", "только", "пока",
        "сделай", "поставь", "могу", "можно", "надо", "хочу", "еще", "ещё", "тут", "там",
    }
)


# «второй», «третий» — так человек называет парное устройство: zal_2, zal_3.
ORDINALS = {"втор": "_2", "трет": "_3"}


def place_words(phrase: str) -> list[str]:
    """«свет в зале» -> ['зале']: слова, которыми фраза называет место."""
    words = phrase.split()
    result: list[str] = []
    for index, word in enumerate(words[:-1]):
        if word in PLACE_PREPOSITIONS:
            nxt = words[index + 1]
            if len(nxt) > 3 and nxt not in FILLER and nxt not in PLACE_STOP:
                result.append(nxt)
    return result


SWITCH_VERBS = tuple(ON_WORDS) + tuple(OFF_WORDS) + tuple(STATUS_WORDS)

ACTION_FORMS = frozenset(
    {str(word).lower() for word in ON_WORDS + OFF_WORDS + STATUS_WORDS + SCRIPT_VERBS + tuple(MEDIA_WORDS)}
)
STATUS_PHRASES = ("что с", "как дела", "как делишки", "что происходит", "что там с")
# Погода и транспорт: вопрос к прибору дома (weather.*, табло отправлений), если такой есть.
WEATHER_WORDS = ("погод", "дожд", "зонт", "прогноз", "снег", "градусов на улице", "холодно на улице", "жарко на улице")
TRANSPORT_HINTS = ("автобус", "трамва", "электричк", "метро", "троллейбус", "маршрутк", "поезд")


def has_signal(text: str, entities: Sequence[Entity]) -> bool:
    """В фразе вообще есть примета команды?

    Нужен, чтобы не отдавать модели вопросы вроде «сколько будет семь на восемь»:
    маленькая локальная модель на них охотно выдумывает вызов прибора. Если во фразе
    нет ни глагола действия, ни имени прибора, ни комнаты, ни слова-вида — это не
    команда дому, и разбирать её моделью нельзя.
    """
    lowered = normalize(text)
    words = set(lowered.split())
    if not words:
        return False
    # Полные формы, а не корни: корень «погас» ловится в слове «погода».
    if words & ACTION_FORMS:
        return True
    if any(item in lowered for item in STATUS_PHRASES):
        return True
    if any(item in lowered for item in WEATHER_WORDS) and any(e.domain == "weather" for e in entities):
        return True
    if any(item in lowered for item in TRANSPORT_HINTS) and any(
        e.domain == "sensor" and is_transport_sensor(e.entity_id) for e in entities
    ):
        return True
    for hint in KIND_HINTS:
        if word_hit(hint, words):
            return True
    for entity in entities:
        for alias in aliases(entity):
            # Предлоги и числа из имён («Свет в зале», «Готовка 15 минут») — не примета:
            # иначе вопрос «какая погода в Риме» считается командой из-за «в».
            meaningful = [
                word
                for word in alias.split()
                if len(word) >= 3 and not word.isdigit() and word not in PLACE_PREPOSITIONS
            ]
            if meaningful and any(word_hit(word, words) for word in meaningful):
                return True
    return False


ROOM_ENDINGS = ("ами", "ями", "ого", "ому", "ой", "ей", "ую", "юю", "ая", "яя",
                "ом", "ем", "ах", "ях", "а", "я", "е", "у", "ю", "ы", "и", "о")


@lru_cache(maxsize=2048)
def room_forms(value: str) -> frozenset[str]:
    return frozenset({value} | {value[:-len(end)] for end in ROOM_ENDINGS
                               if value.endswith(end) and len(value) - len(end) >= 3})


def room_word_hit(name: str, word: str) -> bool:
    """Compare Russian room names with common case endings."""
    return not room_forms(name).isdisjoint(room_forms(word))


def area_hit(entity: Entity, token: str) -> bool:
    """Комната из фразы — по полю area устройства (а не по имени/id)."""
    if not entity.area or token in GENERIC:
        return False
    return room_word_hit(normalize(entity.area), token)


def explains(entity: Entity, token: str) -> bool:
    """Устройство объясняет слово фразы: «ванной» — по названию или комнате."""
    if token in GENERIC:
        return False
    return any(word_hit(word, {token}) for word in aliases(entity))


def names_place(entity: Entity, token: str) -> bool:
    """Название прибора называет место по словам: «Свет в зале» — «зале».

    `score` считает совпадение по словам, а объяснение места раньше сравнивало
    название целиком. Из-за этого фильтр места выбрасывал устройство, чьё имя
    точнее всех совпало с фразой, и «свет в зале» уходил на «Зал» из реестра.
    Служебные слова («в», «на») в названии ничего не объясняют.
    """
    if token in GENERIC:
        return False
    return any(
        room_word_hit(word, token)
        for alias in aliases(entity)
        for word in alias.split()
        if len(word) >= 3 and word not in PLACE_PREPOSITIONS
    )


def device_tokens(phrase: str, entities: Sequence[Entity]) -> set[str]:
    """Слова фразы, которые называют прибор: без места, служебных и общих слов."""
    words = set(phrase.split()) - set(place_words(phrase)) - FILLER - GENERIC
    return {word for word in words if any(explains(entity, word) for entity in entities)}


def explained_tokens(entity: Entity, words: set[str]) -> set[str]:
    """Какие слова фразы это устройство объясняет своим названием.

    По словам названия, как `score`: «Свет в зале» объясняет «зале», и тогда
    «Зал» из реестра не выглядит более точным ответом.
    """
    return {word for word in words if names_place(entity, word)}


# Слово во фразе -> что должно быть в entity_id: «ночник» — это не люстра.
KIND_HINTS = {
    "ночник": ("nightlight",),
    "ночная лампа": ("nightlight",),
}

# Синонимы, которыми просят свет: «лампа», «люстра», «освещение» — то же самое.
LIGHT_WORDS = (
    "свет", "лампа", "лампы", "лампу", "лампоч", "люстра", "люстру", "освещение",
    "светильник", "подсветка", "подсветку",
)

# Слова, после которых ночник и техника точно не ответ: «свет», «лампа», «люстра».
# «Подсветка» сюда не входит — в этом доме так зовут ленту и ночник.
CORE_LIGHT_WORDS = ("свет", "лампа", "лампы", "лампу", "лампоч", "люстра", "люстру", "освещение", "светильник")

# Техника, которую HA тоже отдаёт как light. Светом она не является, и «включи свет»
# не должен упираться в неё, даже если комната в её названии совпала.
APPLIANCE_ROOTS = (
    "увлажнит", "вентилятор", "обогревател", "кондиционер", "осушител", "очистител",
    "ионизатор", "аромадиффузор",
)


def is_light_phrase(phrase: str) -> bool:
    """То же, что wants_light, но имя не затеняется локальной переменной в разборе."""
    return wants_light(phrase)


def wants_light(phrase: str) -> bool:
    """Фраза просит именно свет, а не другой прибор.

    «Подсветка» и «лента» сюда не входят: в этом доме подсветкой зовут ночник
    и ленту, и фильтр ночников не должен их выбрасывать.
    """
    words = set(phrase.split())
    return any(word_hit(core, words) for core in CORE_LIGHT_WORDS)


def names_appliance(entity: Entity) -> bool:
    """«Увлажнитель Зал» — техника, а не лампа, хотя домен light."""
    haystack = normalize(f"{entity.name or ''} {entity.entity_id}")
    return any(root in haystack for root in APPLIANCE_ROOTS)


def wants_appliance(phrase: str) -> bool:
    """Фраза называет саму технику: «включи увлажнитель» — тогда её и берём."""
    return any(root in phrase for root in APPLIANCE_ROOTS)


HOST_METRIC_WORDS = (
    "system_temperature", "температура системы", "system status", "статус системы",
    "system_", "процессор", "нагрузка",
)


def names_host_metric(entity: Entity) -> bool:
    """Датчик самой железки (NAS, роутер), а не измерение комнаты."""
    blob = f"{entity.entity_id} {entity.name or ''}".lower()
    return any(word in blob for word in HOST_METRIC_WORDS)




# «Ленту один», «первую ленту», «ленту 2» — номер прибора среди одинаково названных.
SPOKEN_NUMBERS = {
    "один": 1, "одну": 1, "одна": 1, "первый": 1, "первую": 1, "первая": 1, "первое": 1,
    "два": 2, "две": 2, "второй": 2, "вторую": 2, "вторая": 2, "второе": 2,
    "три": 3, "третий": 3, "третью": 3, "третья": 3, "третье": 3,
    "четыре": 4, "четвертый": 4, "четвертую": 4, "четвертая": 4,
}


def spoken_number(text: str) -> int | None:
    """Номер из фразы: «1», «один», «первую» — только 1–9, иначе None."""
    for word in normalize(text).split():
        if word.isdigit() and 1 <= int(word) <= 9:
            return int(word)
        if word in SPOKEN_NUMBERS:
            return SPOKEN_NUMBERS[word]
    return None


def _number_and_base(entity: Entity) -> tuple[int | None, str]:
    """Номер в названии («Lenta1 Light», «Свет зал 2») и название без номера."""
    name = normalize(entity.name or "")
    groups = re.findall(r"\d+", name)
    if len(groups) == 1 and len(groups[0]) <= 2:
        return int(groups[0]), re.sub(r"\s+", " ", re.sub(r"\d+", " ", name)).strip()
    tail = re.search(r"_(\d)$", entity.entity_id)
    if tail:
        return int(tail.group(1)), name
    return None, name


def numbered_exact(pool: Sequence[Entity], number: int) -> list[Entity] | None:
    """Приборы с названным номером среди одинаково названных, иначе None."""
    groups: dict[str, list[tuple[int | None, Entity]]] = {}
    for entity in pool:
        value, base = _number_and_base(entity)
        groups.setdefault(base, []).append((value, entity))
    for members in groups.values():
        numbers = {value for value, _ in members if value is not None}
        if len(members) < 2 or not numbers:
            continue
        exact = [entity for value, entity in members if value == number]
        if not exact and number == 1:
            exact = [entity for value, entity in members if value is None]
        if exact:
            return exact
    return None


def numbered_pick(pool: Sequence[Entity], number: int) -> list[Entity]:
    """Оставить в пуле названный номер среди нумерованных близнецов; иначе пул не меняется."""
    exact = numbered_exact(pool, number)
    if not exact:
        return list(pool)
    base = _number_and_base(exact[0])[1]
    return exact + [entity for entity in pool if _number_and_base(entity)[1] != base]


def numbered_twins(candidates: Sequence[Entity]) -> bool:
    """«Свет зал» и «Свет зал 2» — одно название с номером: только их и стоит спрашивать.

    Всё остальное, где правила сомневаются, разбирает модель, а не переспрос.
    """
    if len(candidates) < 2:
        return False
    bases = set()
    for entity in candidates:
        base = re.sub(r"[\s_\-]*\d+$", "", normalize(entity.name or ""))
        if not base:
            return False
        bases.add(base)
    return len(bases) == 1



# Чем можно управлять. Датчик — нельзя: «переключи подсветку» не должен
# отправить turn_on датчику движения.
CONTROLLABLE = frozenset(
    {
        "light", "switch", "cover", "fan", "climate", "humidifier", "media_player",
        "script", "scene", "vacuum", "lock", "valve", "water_heater", "input_boolean",
        "remote", "siren", "camera", "button",
    }
)


def choose(phrase: str, candidates: Sequence[Entity]) -> Entity | None:
    """Ответ на уточнение: «второй», «люстра», «ночник»."""
    text = normalize(phrase)
    words = set(text.split())
    if not candidates:
        return None
    for index, word in enumerate(("первый", "первая", "второй", "вторая", "третий", "третья")):
        if word in words:
            position = index // 2
            return candidates[position] if position < len(candidates) else None
    digits = re.search(r"\b([1-9])\b", text)
    if digits:
        position = int(digits.group(1)) - 1
        return candidates[position] if position < len(candidates) else None
    # «ночник», «люстра», «верхний» — по слову выбираем из названных кандидатов.
    scored = [(score(entity, text), entity) for entity in candidates]
    best = max((value for value, _ in scored), default=0)
    top = [entity for value, entity in scored if value == best]
    return top[0] if best > 0 and len(top) == 1 else None


# Служебные переключатели внутри устройства: их не просят голосом.
SERVICE_SWITCH_WORDS = (
    "блокировка",
    "child lock",
    "childlock",
    "светодиод",
    "индикатор",
    "disable led",
    "led disable",
    "перезагруз",
    "reboot",
    "сброс",
    "reset",
    "обновлен",
    "update",
    "firmware",
    "прошивк",
)


def is_service_switch(entity: Entity) -> bool:
    """«Ikea спальня Блокировка от детей» — настройка, а не устройство."""
    if entity.domain not in ("switch", "button", "select", "number"):
        return False
    haystack = f"{entity.entity_id} {entity.name}".lower()
    return any(word in haystack for word in SERVICE_SWITCH_WORDS)


# Домены, у которых комната обычно не задана: «телевизор в зале» — это телевизор.
SOFT_PLACE_DOMAINS = frozenset({"media_player", "script", "scene", "remote", "camera"})


def implied_places(text: str, entities: Sequence[Entity], places: Sequence[str]) -> list[str]:
    """Комната без предлога: «в туалете и ванной» — «ванная» тоже место.

    Признак аккуратный, чтобы «включи свет и телевизор» не превратилось в две комнаты:
    слово после «и» считается комнатой, только если оно называет комнату у приборов
    и само по себе не является названием прибора («Телевизор» — является).
    """
    if len(places) != 1:
        return []
    words = text.split()
    found: list[str] = []
    names = {normalize(entity.name) for entity in entities if entity.domain in CONTROLLABLE}
    for index, word in enumerate(words[:-1]):
        if word not in ("и", "или"):
            continue
        candidate = words[index + 1]
        if (
            candidate in PLACE_PREPOSITIONS
            or len(candidate) < 4
            or candidate in FILLER
            or candidate in GENERIC
            or candidate in ACTION_FORMS
            or candidate in places
            or candidate in found
        ):
            continue
        if candidate in names:
            # Это название прибора целиком («телевизор»), а не комната.
            continue
        rooms = [
            entity
            for entity in entities
            if entity.domain in CONTROLLABLE and names_place(entity, candidate)
        ]
        if rooms:
            found.append(candidate)
    return found


def names_extra_light(entity: Entity) -> bool:
    """Ночник, ambilight, лента — это свет, но не «лампа»."""
    haystack = f"{entity.entity_id} {entity.name}".lower()
    return any(word in haystack for word in ("nightlight", "ambilight", "лент", "led_ring", "гирлянд"))


STRIP_WORDS = ("лент", "ambilight", "backlight", "light_bars", "light bars", "подсвет", "strip", "гирлянд", "led_ring")
NIGHT_WORDS = ("nightlight", "ночник")
# Слова фразы: «лента», «подсветка» — это ленты и подсветка, а не потолочная лампа.
STRIP_PHRASE_WORDS = frozenset({"лента", "ленту", "ленты", "ленте", "подсветка", "подсветку", "подсветки", "амбилайт", "ambilight"})
# Множественное число: «включи ленты в спальне» — все ленты комнаты, а не одна.
STRIP_PLURAL_WORDS = frozenset({"ленты", "подсветки"})
WHOLE_PHRASE_WORDS = frozenset({"весь", "все", "всё", "всю", "всех"})


def names_strip(entity: Entity) -> bool:
    """Лента или подсветка: горит сбоку, за телевизором, по периметру — не потолочная лампа."""
    haystack = f"{entity.entity_id} {entity.name}".lower()
    return any(word in haystack for word in STRIP_WORDS)


def names_night(entity: Entity) -> bool:
    haystack = f"{entity.entity_id} {entity.name}".lower()
    return any(word in haystack for word in NIGHT_WORDS)


def names_a_lamp(entity: Entity) -> bool:
    """Имя прибора должно говорить, что это светильник.

    В доме есть сущности с именем комнаты («Зал») и техника с доменом light
    («Увлажнитель Зал»): «выключи свет в зале» их не трогает.
    """
    name = (entity.name or "").lower()
    if any(word in name for word in ("свет", "ламп", "люстр", "лент", "ночник", "подсвет", "светильник", "гирлянд")):
        return True
    return any(
        word in entity.entity_id for word in ("nightlight", "ceiling", "ambilight", "strip", "magichome", "spot")
    )


def pick_fallback(
    targets: list[str], spare: list[str], is_on, service: str | None
) -> list[str]:
    """Что гасить, если «свет» в комнате уже погашен, а ночник ещё горит."""
    if service != "turn_off":
        return []
    if any(is_on(item) for item in targets):
        return []
    return [item for item in spare if item not in targets and is_on(item)]


def light_only_phrase(text: str) -> bool:
    """Фраза просит только свет комнаты: ни другого прибора, ни отсрочки, ни «второго»."""
    left = (
        set(text.split())
        - set(place_words(text))
        - FILLER
        - set(GENERIC)
        - set(LIGHT_SYNONYMS)
        - set(SWITCH_VERBS)
        - set(ACTION_FORMS)
        - WHOLE_PHRASE_WORDS
        - STRIP_PHRASE_WORDS
        - {"ночник", "ночники", "в", "на", "и"}
    )
    strip_named = bool(set(text.split()) & STRIP_PHRASE_WORDS)
    # «Второй свет в зале» — парный прибор zal_2, это разбирает отдельное правило: такие слова не отбрасываем.
    left = {
        word
        for word in left
        if not word.isdigit()
        and not (
            word in SPOKEN_NUMBERS
            and (strip_named or not any(word.startswith(ordinal) for ordinal in ORDINALS))
        )
    }
    return not left


LAMP_PLURAL_WORDS = frozenset({"лампы", "лампочки", "светильники", "люстры"})


def room_lights(entities: Sequence[Entity], place: str) -> tuple[list[str], list[str], list[str]]:
    """Светильники комнаты по категориям: (обычные лампы, ночники, ленты и подсветка)."""
    registered = any(area_hit(entity, place) for entity in entities)
    lights = [
        entity
        for entity in entities
        if entity.domain == "light"
        and names_place(entity, place)
        and (not registered or not entity.area or area_hit(entity, place))
        and not names_appliance(entity)
        and "led_ring" not in entity.entity_id
        and (names_a_lamp(entity) or names_strip(entity))
    ]
    strips = [entity.entity_id for entity in lights if names_strip(entity)]
    nights = [entity.entity_id for entity in lights if names_night(entity) and not names_strip(entity)]
    lamps = [entity.entity_id for entity in lights if not names_strip(entity) and not names_night(entity)]
    return lamps, nights, strips


def all_lights_in_place(
    phrase: str, entities: Sequence[Entity], place: str
) -> tuple[list[str], list[str]]:
    """Светильники комнаты: основные и «добавочные» (ночник, ambilight, лента).

    «Выключи свет на кухне» — это потолочный свет, а не заодно ночник: добавочные
    попадают в ответ только когда основных в комнате нет. Запасной список нужен
    на случай, когда всё основное уже погашено, а добавочное горит: тогда человеку
    именно его и надо выключить.
    Технику (увлажнитель, вентилятор) не трогаем.
    """
    words = set(normalize(phrase).split())
    # Слова «лента», «ночник», «лампы» запускают разбор только в команде: «что с ночником» — вопрос.
    named = bool(words & (STRIP_PHRASE_WORDS | LAMP_PLURAL_WORDS | {"ночник", "ночники"}))
    if not wants_light(phrase) and not (named and has_action_verb(normalize(phrase))):
        return [], []
    lamps, nights, strips = room_lights(entities, place)
    # Слово категории главнее слова «все»: «все ленты» — это только ленты, а не весь свет.
    # «Выключи ленту в зале» — только ленты и подсветка комнаты.
    if words & STRIP_PHRASE_WORDS:
        if words & (STRIP_PLURAL_WORDS | WHOLE_PHRASE_WORDS) or len(strips) <= 1:
            return (strips, []) if strips else ([], [])
        # «Ленту один» — по номеру среди нумерованных лент комнаты.
        number = spoken_number(phrase)
        if number is not None:
            exact = numbered_exact([entity for entity in entities if entity.entity_id in strips], number)
            if exact and len(exact) == 1:
                return [exact[0].entity_id], []
        # Одна лента в единственном числе, а лент несколько: одинаковые по названию — все,
        # разные — не угадываем (отдаём модели).
        names = {entity.name for entity in entities if entity.entity_id in strips}
        return (strips, []) if len(names) == 1 else ([], [])
    # «Ночник» назван — только ночник.
    if words & {"ночник", "ночники"}:
        return (nights, []) if nights else ([], [])
    # «Все лампы» и просто «лампы» — все обычные лампы комнаты, без ночника и лент.
    if words & LAMP_PLURAL_WORDS:
        return (lamps, []) if lamps else ([], [])
    # «Выключи весь свет в зале» — всё: лампы, ночник, ленты и подсветка.
    if words & WHOLE_PHRASE_WORDS:
        whole = lamps + nights + strips
        return (whole, []) if whole else ([], [])
    # Просто «свет в зале»: потолочные лампы. Ночник — запасной, только если лампы погашены.
    # Ленту и подсветку сюда не добавляем никогда.
    if len(lamps) == 1:
        return lamps, nights
    if lamps:
        # Несколько ламп с одним названием — для человека это одна единица: переключаем все.
        # С разными названиями — какую, неизвестно: отдаём модели.
        names = {entity.name for entity in entities if entity.entity_id in lamps}
        if len(names) == 1:
            return lamps, nights
        # Название ровно «Свет <комната>» — это и есть «свет в комнате», остальные лампы — другие единицы.
        root = normalize(place)[: max(3, len(normalize(place)) - 2)]
        plain = [
            entity.entity_id
            for entity in entities
            if entity.entity_id in lamps
            and [t for t in normalize(entity.name).split() if not t.startswith(root)] == ["свет"]
        ]
        return (plain, nights) if len(plain) == 1 else ([], [])
    return nights, []


def _light_ids(action: Action, by_id: dict[str, Entity]) -> list[str] | None:
    """Все цели действия — светильники? Тогда их список, иначе None."""
    raw = action.arguments.get("entity_ids")
    ids = list(raw) if isinstance(raw, list) else [action.arguments.get("entity_id")]
    if not ids or not all(isinstance(i, str) and i in by_id and by_id[i].domain == "light" for i in ids):
        return None
    return ids


def _with_ids(action: Action, ids: list[str]) -> Action:
    arguments = {k: v for k, v in action.arguments.items() if k not in ("entity_id", "entity_ids")}
    if len(ids) == 1:
        arguments["entity_id"] = ids[0]
    else:
        arguments["entity_ids"] = ids
    return Action(action.name, arguments)


def unit_lights(
    phrase: str,
    actions: list[Action],
    entities: Sequence[Entity],
    aliases: dict[str, str] | None = None,
) -> list[Action]:
    """Привести выбор светильников модели к смыслу фразы.

    «Весь свет в зале» — вся группа комнаты (лампы, ночник, ленты, подсветка).
    Без «весь» — одна единица: одна обычная лампа; ночник только если сказано
    «ночник», лента или подсветка — только если сказано «лента» или «подсветка».
    """
    text = apply_area_aliases(normalize(phrase), aliases or {})
    words = set(text.split())
    whole = bool(words & WHOLE_PHRASE_WORDS)
    named_strip = bool(words & STRIP_PHRASE_WORDS)
    named_night = bool(words & {"ночник", "ночники"})
    rooms = place_words(text)
    by_id = {entity.entity_id: entity for entity in entities}
    result: list[Action] = []
    for action in actions:
        ids = _light_ids(action, by_id) if action.name == "set_device_state" else None
        if ids is None or ids == ["all"]:
            result.append(action)
            continue
        grouped = whole or named_strip or named_night or bool(words & LAMP_PLURAL_WORDS)
        if grouped and len(rooms) == 1:
            # «Весь свет» — вся группа комнаты; «ленты», «ночник», «лампы» — только эта категория.
            main, extra = all_lights_in_place(text, entities, rooms[0])
            group = main + extra
            result.append(_with_ids(action, group) if group else action)
            continue
        if grouped:
            result.append(action)
            continue
        keep = [
            i
            for i in ids
            if (named_strip or not names_strip(by_id[i]))
            and (named_night or not names_night(by_id[i]))
        ]
        if not keep:
            result.append(action)
            continue
        # Единица: если осталось несколько обычных ламп, оставляем первую (выбор неоднозначен, см. отчёт).
        result.append(_with_ids(action, keep[:1]))
    return result


def steer_light(phrase: str, actions: list[Action], entities: Sequence[Entity]) -> list[Action]:
    """«Включи лампу в зале» не должно включать ночник: в комнате есть обычная лампа.

    Правило для ответов модели: если фраза просит свет, а выбрано ночное светило
    и в той же комнате есть ровно одна обычная лампа — берём лампу.
    """
    text = normalize(phrase)
    if not wants_light(text):
        return actions
    by_id = {entity.entity_id: entity for entity in entities}
    words = place_words(text)
    fixed: list[Action] = []
    for action in actions:
        target = action.arguments.get("entity_id")
        entity = by_id.get(target) if isinstance(target, str) else None
        if (
            action.name == "set_device_state"
            and entity is not None
            and entity.domain == "light"
            and "nightlight" in entity.entity_id
        ):
            room = [word for word in words if names_place(entity, word)]
            twins = [
                other
                for other in entities
                if other.domain == "light"
                and not names_extra_light(other)
                and not names_appliance(other)
                and room
                and all(names_place(other, word) for word in room)
            ]
            if len(twins) == 1:
                LOGGER.debug("модель выбрала ночник, беру лампу: %s", twins[0].entity_id)
                action = Action(action.name, {**action.arguments, "entity_id": twins[0].entity_id})
        fixed.append(action)
    return fixed


def tie_candidates(
    phrase: str, entities: Sequence[Entity], domain: str | None = None
) -> tuple[Entity | None, list[Entity]]:
    """Победитель и спорящие с ним на равных. Второй список — для уточнения."""
    # Глагол включения/выключения — не примета прибора: без этого фраза «выключи свет
    # в туалете» проигрывала сценарию «выключи ...», у которого в названии есть глагол.
    words = set(phrase.split()) - set(SWITCH_VERBS)
    places = place_words(phrase)
    if domain is None:
        pool = [entity for entity in entities if entity.domain in CONTROLLABLE]
    else:
        pool = [entity for entity in entities if entity.domain == domain]
    pool = [entity for entity in pool if not is_service_switch(entity)]
    if not pool:
        return None, []

    # «ночник» просит ночник, «лампа» и «люстра» — наоборот, не ночник.
    for word, marks in KIND_HINTS.items():
        if word in phrase:
            hinted = [entity for entity in pool if any(mark in entity.entity_id for mark in marks)]
            if hinted:
                pool = hinted
            break

    # «второй свет в зале», «вторая лампа в спальне» — у парных устройств есть _2.
    for ordinal, suffix in ORDINALS.items():
        if ordinal in phrase:
            paired = [entity for entity in pool if entity.entity_id.endswith(suffix)]
            if paired:
                pool = paired
            break
    spoken = spoken_number(phrase)
    if spoken is not None and not any(ordinal in phrase for ordinal in ORDINALS):
        pool = numbered_pick(pool, spoken)
    if places:
        registered = [place for place in places if any(area_hit(e, place) for e in entities)]
        pool = [e for e in pool if not e.area or all(area_hit(e, place) for place in registered)]
        in_place = [entity for entity in pool if all(names_place(entity, place) for place in places)]
        # Плеер обычно без зоны: «телевизор в зале» не должен остаться без адресата
        # только потому, что комната у него не заполнена в реестре.
        explicit = [
            entity
            for entity in pool
            if entity.domain in SOFT_PLACE_DOMAINS
            and explained_tokens(entity, words - set(places) - FILLER)
        ]
        if not in_place:
            # Дом с латинскими id и русскими комнатами: имя комнаты не попало ни в id,
            # ни в имя. Тогда комната берётся из поля area — иначе фраза не решается.
            in_place = [entity for entity in pool if all(area_hit(entity, place) for place in places)]
        if in_place:
            pool = in_place + [entity for entity in explicit if entity not in in_place]
        elif explicit:
            pool = explicit
        else:
            return None, []

    # Названный прибор важнее комнаты: «включи ленту в коридоре» — это лента,
    # хотя в коридоре есть и ночник, и потолочная лампа.
    named_device = {
        word
        for word in words - set(places) - FILLER - GENERIC - set(ACTION_FORMS)
        if len(word) >= 3
    }
    # Но если фраза называет и общий прибор («свет»), не сужаем: «свет в зале и телевизор»
    # — просьба про два прибора, пусть решает общий проход или модель.
    if named_device and not any(word in phrase.split() for word in GENERIC):
        explaining = [
            entity for entity in pool if explained_tokens(entity, named_device) >= named_device
        ]
        if explaining:
            pool = explaining

    # «свет/лампа/люстра» без слова «ночник» — это не ночник, но только если есть выбор:
    # в комнате, где кроме ночника ничего нет, ночник и есть ответ.
    if wants_light(phrase):
        other = [entity for entity in pool if "nightlight" not in entity.entity_id]
        if other:
            pool = other
        # Увлажнитель, вентилятор и прочая техника тоже отдаются как light, но светом
        # не являются: «включи свет в зале» не должен упираться в «Увлажнитель Зал».
        kept = [entity for entity in pool if not names_appliance(entity)]
        if kept:
            pool = kept

    # Слово фразы живёт только в другом домене («телевизор» среди ламп): пул не тот,
    # решать по нему нельзя — пусть попробует общий проход или модель. Но если слово
    # объясняет устройство того же домена («подсветка» — лента в другой комнате),
    # это не повод молчать: комнату из фразы такие слова не отменяют.
    if places or domain is not None:
        pool_domains = {entity.domain for entity in pool}
        outside = set()
        for word in words - set(places) - FILLER - GENERIC - set(ACTION_FORMS):
            owners = [entity for entity in entities if explains(entity, word)]
            if owners and not any(entity.domain in pool_domains for entity in owners):
                outside.add(word)
        if outside:
            return None, []

    candidates = [(score(entity, phrase), entity) for entity in pool]
    best = max((value for value, _ in candidates), default=0)
    top = [entity for value, entity in candidates if value == best and best > 0]
    if domain:
        same_domain = [entity for entity in top if entity.domain == domain]
        if same_domain:
            top = same_domain
    if len(top) != 1:
        # Правила не различают кандидатов — считаем вклады слов.
        allowed = [entity for entity in pool if not domain or entity.domain == domain]
        guess = statistical_selector().choose(phrase, allowed)
        if guess is not None:
            return guess, []
        # Спрашивать есть смысл, только если это близнецы «Свет зал» и «Свет зал 2»:
        # их и человек различит только номером. Всё остальное — сомнение, и его
        # разбирает модель: первый уровень не гадает.
        if len(top) > 1 and numbered_twins(top):
            return None, top
        return None, []
    winner = top[0]

    # Фраза назвала слово, которое объясняет другой прибор, а победитель — нет:
    # «телевизор Sony» не должен уехать на первый попавшийся телевизор.
    own = explained_tokens(winner, words)
    for entity in pool:
        if entity is winner:
            continue
        extra = explained_tokens(entity, words) - own - FILLER
        if extra:
            return None, []

    if domain is None and winner.domain == "sensor":
        return None, []
    return winner, []


def pick(phrase: str, entities: Sequence[Entity], domain: str | None = None) -> Entity | None:
    """Самое длинное совпадение среди устройств, при равенстве — нужный домен.

    Место из фразы — жёсткое условие: «ночник в ванной» не должен включить ночник
    в зале, даже если тот нашёлся по слову «ночник». Если место названо, а ни одно
    устройство его не знает, шаблон молчит и слово получает модель.
    """
    return tie_candidates(phrase, entities, domain)[0]


def light_domain_only(entities: Sequence[Entity]) -> list[Entity]:
    return [entity for entity in entities if entity.domain == "light"]


SENSOR_KIND_WORDS = {
    "humidity": ("влажност", "влажно", "сыро", "сухо", "сухой", "humid"),
    "temperature": ("температур", "градус", "тепло", "холодно", "жарко"),
    "carbon_dioxide": ("углекисл", "co2", "со2"),
}


def room_hit(area: str, text: str) -> bool:
    """«кухня» должна находиться в «на кухне»: сравниваем по корню без окончания."""
    return any(room_word_hit(normalize(area), word) for word in text.split())


PLACE_PREPS = (" в ", " во ", " на ")


def mentions_place(text: str) -> bool:
    """Фраза называет место: «на кухне», «в спальне»."""
    padded = f" {text} "
    return any(prep in padded for prep in PLACE_PREPS)


def sensor_kinds(text: str) -> list[str]:
    """О каких измерениях спрашивают: температура, влажность, углекислый газ."""
    return [kind for kind, words in SENSOR_KIND_WORDS.items() if any(word in text for word in words)]


def pick_sensor(text: str, entities: Sequence[Entity]) -> Entity | None:
    """Датчик под вопрос: «какая влажность в спальне» не должен попадать в датчик дыма.

    Комната из фразы — жёсткое условие, и проверяется она до техники. В доме бывает,
    что единственный живой датчик комнаты живёт в увлажнителе («Увлажнитель Зал» в
    зоне «Гостиная»): тогда он и есть датчик этой комнаты, иначе вопрос остаётся без
    ответа при работающем приборе на столе.
    """
    wanted = sensor_kinds(text)
    places = place_words(text)
    rooms = {entity.area for entity in entities if entity.area and room_hit(entity.area, text)}
    candidates = [
        entity
        for entity in entities
        if entity.domain == "sensor"
        and (not wanted or any(kind in f"{entity.entity_id} {entity.name}".lower() for kind in wanted))
    ]
    if places or rooms:
        # Комната обычно есть в названии («Спальня Температура»), а поле area у таких
        # датчиков пустое — тогда решает название. Зона прибора из реестра — второй путь.
        named = [
            entity for entity in candidates if places and all(names_place(entity, place) for place in places)
        ]
        in_room = [entity for entity in candidates if rooms and entity.area in rooms]
        room_set = named or in_room
        if room_set:
            candidates = room_set
        elif mentions_place(text):
            # Фраза называет место, но такой комнаты в доме нет: отвечать датчиком
            # без комнаты (температура системы NAS) — это выдумка.
            return None
    # Датчик увлажнителя — это датчик увлажнителя, а не комнаты: «какая температура
    # в спальне» спрашивает про спальню, пока об увлажнителе не сказали словами.
    # Но если в комнате кроме него датчиков нет, отказываться не от чего.
    if not wants_appliance(text):
        kept = [entity for entity in candidates if not names_appliance(entity)]
        if kept:
            candidates = kept
    # Метрика самой железки («NAS702AC4 Температура системы») — не температура комнаты,
    # даже если сервер физически стоит на кухне. Спрашивают о ней только словами.
    if not any(word in text for word in ("nas", "систем", "сервер", "желез")):
        candidates = [entity for entity in candidates if not names_host_metric(entity)]
    best = None
    best_score = 0
    for entity in candidates:
        current = score(entity, text)
        if current > best_score:
            best, best_score = entity, current
    if best is None and candidates:
        return candidates[0]
    return best


def _clarify(candidates: Sequence[Entity], action: str, extra: dict[str, Any] | None = None) -> Action:
    arguments: dict[str, Any] = {"candidates": [item.entity_id for item in candidates[:3]], "action": action}
    arguments.update(extra or {})
    return Action("clarify", arguments)


MASS_WORDS = ("свет", "ламп", "люстр", "освещ", "подсвет", "весь дом", "всю квартиру")


ACTION_VERBS = tuple(ON_WORDS) + tuple(OFF_WORDS) + tuple(TOGGLE_WORDS) + tuple(UP_WORDS) + tuple(DOWN_WORDS)


def has_action_verb(phrase: str) -> bool:
    """В фразе есть глагол действия: «включи», «выключи», «громче», «стоп»."""
    return any(word in phrase for word in ACTION_VERBS) or any(word in phrase for word in tuple(MEDIA_WORDS))


def drop_switch_on_question(actions: Sequence[Action], phrase: str) -> list[Action]:
    """Вопрос про измерение ничего не включает и не перечисляет «что горит».

    Модель на 270M на «какая температура на кухне» отвечала то массовым turn_on,
    то статусом зоны («Включено: Зал, Увлажнитель Зал, Свет кухня Ночник»).
    Вопрос без глагола действия оставляет только чтение датчика.
    """
    if not sensor_kinds(phrase) or has_action_verb(phrase):
        return list(actions)
    kept: list[Action] = []
    for action in actions:
        if action.name != "get_device_status":
            continue
        target = str(action.arguments.get("entity_id") or "")
        if target.startswith("sensor."):
            kept.append(action)
    return kept



def mass_allowed(phrase: str) -> bool:
    """«Весь дом» — только когда об этом попросили словами."""
    text = phrase.lower()
    return any(word in text for word in MASS_WORDS)


def drop_mass(actions: Sequence[Action], phrase: str) -> list[Action]:
    """Убирает вызовы «включи всё», если фраза об этом не просила.

    Модель на 270M иногда отвечает массовым вызовом на посторонний вопрос
    («какая погода в Риме» → включить весь свет). Такое лучше считать «не понял».
    """
    if mass_allowed(phrase):
        return list(actions)
    kept: list[Action] = []
    for action in actions:
        target = str(action.arguments.get("entity_id") or "")
        area = str(action.arguments.get("area") or "")
        if target in ("all", "*", "") or area in ("дом", "весь дом"):
            continue
        kept.append(action)
    return kept


def parse_area_aliases(raw: str | None) -> dict[str, str]:
    """«зал = Гостиная» по строке -> {'зал': 'Гостиная'}.

    Нужно ровно для случая «одна комната, два названия»: зона в реестре называется
    «Гостиная», а человек говорит «в зале». И наоборот — когда это правда разные
    комнаты, список пуст и ничего не склеивается само.
    """
    result: dict[str, str] = {}
    for line in str(raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        word, _, area = line.partition("=")
        word = normalize(word)
        area = area.strip()
        if len(word) >= 3 and area:
            result[word] = area
    return result


def apply_area_aliases(text: str, aliases: dict[str, str]) -> str:
    """Заменить слово-синоним на корень зоны: «в зале» -> «в гостин».

    Корень, а не полное имя: «в гостиной», «гостиная», «из гостиной» — одно и то же
    место, и `room_hit`/`names_place` ищут именно корень.
    """
    if not aliases:
        return text
    words = []
    for word in text.split():
        target = None
        for alias, area in aliases.items():
            if word == alias or word in {alias + suffix for suffix in ("е", "у", "а", "ом", "ы", "ах")}:
                target = area
                break
        if target is None:
            words.append(word)
            continue
        root = normalize(target).rstrip("аяыио")
        words.append(root if len(root) >= 3 else word)
    return " ".join(words)


def named_script(
    text: str, scripts: Sequence[Entity], entities: Sequence[Entity], area_aliases: dict[str, str]
) -> list[Action] | None:
    """Match a spoken title before fuzzy device selection, preserving numbers and rooms."""
    if not scripts:
        return None
    rooms = {normalize(e.area) for e in entities if e.area}
    rooms.update(normalize(v) for v in area_aliases.values())
    def room(word):
        for name in rooms:
            root = name.rstrip("аяыио")
            if len(root) >= 3 and word.startswith(root) and word[len(root):] in ("", "а", "ая", "ой", "у", "ую", "е", "и", "я", "ю"):
                return name
        return None

    def split(title):
        title = normalize(title)
        # Russian ASR may spell out a TV channel number.
        title = re.sub(r"\bдвадцать четыре\b", "24", title)
        title = re.sub(r"\b(росси[яю]) (?:один|первая)\b", r"\1 1", title)
        words = apply_area_aliases(title, area_aliases).split()
        locations = {room(w) for w in words} - {None}
        tokens = [w for w in words if not room(w) and w not in
                  ("в", "во", "на", "пожалуйста", "сценарий", "скрипт", "канал", "давай", "ну")]
        return locations, tokens

    places, tokens = split(text)
    if not tokens:
        return None
    off = tokens[0] in OFF_WORDS
    explicit = tokens[0] in (*SCRIPT_VERBS, *ON_WORDS, *OFF_WORDS, "активируй", "покажи")
    if explicit:
        tokens.pop(0)
    if not tokens:
        return None
    digits = [w for w in tokens if w.isdigit()]
    words = [w for w in tokens if not w.isdigit()]
    if not words or not (explicit or digits):
        return None
    options = []
    mismatch = False
    for script in scripts:
        where, _ = split(script.name)
        if script.area:
            where.add(normalize(script.area))
        for alias in aliases(script):
            if len(alias.split()) == 1 and room(apply_area_aliases(alias, area_aliases)):
                where.add(room(apply_area_aliases(alias, area_aliases)))
        for title in (script.name, *script.voice_aliases):
            _, parts = split(title)
            if not parts:
                continue
            stop = parts[0] in ("выключи", "выключить", "отключить", "погаси", "остановить", "останови")
            if stop or parts[0] in ("включи", "включить", "запусти", "запустить", "начни", "начать", "выполни", "выполнить", "вруби", "поставь"):
                parts.pop(0)
            if off != stop:
                continue
            names = [w for w in parts if not w.isdigit()]
            if not all(any(w == n or (len(n) >= 5 and room_word_hit(n, w)) for n in names) for w in words):
                continue
            if digits != [w for w in parts if w.isdigit()]:
                mismatch |= bool(digits and any(w.isdigit() for w in parts))
                continue
            if len(names) != len(words) and not digits:
                continue
            if places and not places <= where:
                mismatch = True
                continue
            score = (len(names) == len(words), title in script.voice_aliases)
            options.append((score, script))
    if not options:
        return [Action("script_mismatch", {})] if mismatch else None
    best = max(score for score, _ in options)
    winners = {e.entity_id: e for score, e in options if score == best}
    if len(winners) != 1:
        return [_clarify(list(winners.values()), "run_script")]
    return [Action("run_script", {"script_id": next(iter(winners))})]


def _match_script(
    text: str, scripts: Sequence[Entity], entities: Sequence[Entity]
) -> list[Action] | None:
    """Сценарий по названию: «включи Москва 24 в зале» -> script.google_zal_24.

    Отдельной функцией, потому что фразу приходится пробовать дважды: синонимы
    комнат переписывают «в зале» в «в гостиной», а в названии канала стоит «в зале».
    """
    places = place_words(text)
    named = {
        word
        for word in set(text.split())
        - set(places)
        - FILLER
        - set(GENERIC)
        - set(ACTION_FORMS)
        - set(SCRIPT_VERBS)
        if len(word) >= 3 and not word.isdigit()
    }
    covering = [entity for entity in scripts if named and explained_tokens(entity, named) >= named]
    if covering and places:
        in_place = [entity for entity in covering if all(names_place(entity, place) for place in places)]
        covering = in_place
    digits = {word for word in set(text.split()) if word.isdigit()}
    if covering and digits:
        # «Москва 24 в зале» и «Москва 1 в зале» — номер канала и есть примета.
        covering = [e for e in covering if digits == set(re.findall(r"\b\d+\b", e.name))]
    # Сценарий не должен спорить с прибором: «включи ленту в зале» — это лента,
    # а не сценарий «Выключить ленты». И обратный глагол в названии сценария
    # не наш: на «включи» нельзя запускать «Выключить ...».
    wants_off = any(word in text for word in OFF_WORDS)
    wants_on = any(word in text for word in ON_WORDS)

    def verb_fits(entity: Entity) -> bool:
        name = normalize(entity.name)
        if wants_off and any(word in name for word in ON_WORDS):
            return False
        return not (wants_on and any(word in name for word in OFF_WORDS))

    covering = [entity for entity in covering if verb_fits(entity)]
    # Прибор, который объясняет те же слова и стоит в той же комнате, сильнее сценария.
    device_twin = [
        entity
        for entity in entities
        if entity.domain not in ("script", "scene")
        and entity.domain in CONTROLLABLE
        and named
        and explained_tokens(entity, named) >= named
        and (not places or all(names_place(entity, place) for place in places))
    ]
    if device_twin:
        covering = []
    if len(covering) > 1 and any(verb in text for verb in SCRIPT_VERBS):
        return [_clarify(covering, "run_script")]
    if not device_twin and len(covering) == 1:
        return [Action("run_script", {"script_id": covering[0].entity_id})]
    return None


def mentions_light(text: str) -> bool:
    """«свет» отдельным словом: «рассвет» — сценарий, а не команда включить свет."""
    return any(word.rstrip("аеуоыи") == "свет" for word in text.split())


def _match_unguarded(
    phrase: str,
    entities: Sequence[Entity],
    aliases: dict[str, str] | None = None,
    _allow_split: bool = True,
) -> list[Action] | None:
    """Разбор шаблонами без защитного слоя: его вызывает только match()."""
    text = normalize(phrase)
    if not text:
        return None
    # Составная команда из двух явных действий: «выключи свет в зале и включи телевизор».
    if _allow_split:
        parts = [
            part.strip()
            for part in re.split(r"\b(?:а еще|а ещё|а потом|потом|также|и)\b|,", text)
            if part.strip()
        ]
        if len(parts) >= 2 and all(
            has_action_verb(part) or any(v in part for v in SCRIPT_VERBS) for part in parts
        ):
            combined: list[Action] = []
            ok = True
            for part in parts:
                sub = match(part, entities, aliases, _allow_split=False)
                if not sub or any(a.name in ("clarify", "script_mismatch") for a in sub):
                    ok = False
                    break
                combined.extend(sub)
            if ok and len(combined) >= 2:
                return combined
    original = text
    direct = named_script(text, [e for e in entities if e.domain == "script"], entities, aliases or {})
    # «Выключи ленты в спальне» похоже на скрипт «Выключить ленты», но это команда прибору:
    # несовпадение комнаты для скрипта здесь ничего не значит.
    device_phrase = is_light_phrase(text) or bool(set(text.split()) & STRIP_PHRASE_WORDS)
    if direct and not (device_phrase and direct[0].name == "script_mismatch"):
        return direct
    text = apply_area_aliases(text, aliases or {})
    places = place_words(text)
    if len(places) == 1:
        places = places + implied_places(text, entities, places)
    if len(places) == 1 and light_only_phrase(text):
        whole_room, spare = all_lights_in_place(text, entities, places[0])
        if not whole_room and (
            set(text.split()) & STRIP_PHRASE_WORDS or len(room_lights(entities, places[0])[0]) > 1
        ):
            # Лент в комнате нет или ламп несколько с разными названиями — не угадываем
            # и не подменяем ночником: пусть решит модель.
            return None
        if whole_room:
            service = (
                "turn_off"
                if any(word in text for word in OFF_WORDS)
                else "toggle"
                if any(word in text for word in TOGGLE_WORDS)
                else "turn_on"
            )
            arguments: dict[str, object] = (
                {"entity_id": whole_room[0], "service": service}
                if len(whole_room) == 1
                else {"entity_ids": whole_room, "service": service}
            )
            if spare and service == "turn_off":
                # Если основное уже погашено, гасим добавочное — ночник в комнате.
                arguments["fallback_ids"] = spare
            return [Action("set_device_state", arguments)]

    # Две комнаты в одной фразе: «включи свет в туалете и в ванной».
    # Каждая комната разбирается отдельно и тем же набором правил; если хоть одна
    # не даёт ровно одного прибора — молчим и отдаём фразу модели.
    if len(places) >= 2:
        picked: list[str] = []
        for place in places:
            rest = [word for word in text.split() if word == place or word not in set(places)]
            # «в туалете и ванной»: у второй комнаты предлога нет, а без него место
            # не считается местом и комнаты в споре не различаются. Возвращаем предлог.
            at = rest.index(place) if place in rest else -1
            if at > 0 and rest[at - 1] not in PLACE_PREPOSITIONS:
                rest.insert(at, "в")
            target, tied = tie_candidates(" ".join(rest), entities)
            if target is None or tied:
                picked = []
                break
            picked.append(target.entity_id)
        unique = list(dict.fromkeys(picked))
        if len(unique) >= 2:
            service = (
                "turn_off"
                if any(word in text for word in OFF_WORDS)
                else "toggle"
                if any(word in text for word in TOGGLE_WORDS)
                else "turn_on"
            )
            return [Action("set_device_state", {"entity_ids": unique, "service": service})]

    # «весь свет» — единственная команда, которая намеренно не называет устройство
    if any(word in text for word in ALL_LIGHT):
        lights = light_domain_only(entities)
        if not lights:
            return None
        if any(word in text for word in OFF_WORDS):
            return [Action("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_off"})]
        if any(word in text for word in ON_WORDS):
            return [Action("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_on"})]
        return None

    delay = None
    if "через" in text or "спустя" in text:
        minutes = number_from(text)
        if minutes and "минут" in text:
            delay = minutes

    # Цвет: «сделай свет в зале синим»
    for root, color in COLORS.items():
        if root in text:
            target, tied = tie_candidates(text, entities, "light")
            if target is not None and target.domain == "light":
                return [Action("set_light_color", {"entity_id": target.entity_id, "color": color})]
            if len(tied) > 1:
                return [_clarify(tied, "set_light_color", {"color": color})]
            break

    # Сценарии и каналы: «запусти Москва 24 в зале», но и «включи Москва 24 в зале».
    # Каналы в этом доме живут сценариями, и «включи» — обычный глагол для канала.
    # Сценарий выигрывает, если его название объясняет все названные слова фразы,
    # а комната из предлога («в зале») отсекает соседний канал из другой комнаты.
    scripts = [entity for entity in entities if entity.domain == "script"]
    if scripts:
        action = _match_script(text, scripts, entities)
        if action is None and original != text:
            action = _match_script(original, scripts, entities)
        if action is not None:
            return action

    # Яркость: «яркость 30», «ярче», «тусклее на 20»
    if "ярк" in text or "процент" in text or any(word in text for word in UP_WORDS + DOWN_WORDS):
        target, tied = tie_candidates(text, entities, "light")
        if target is not None and target.domain == "light":
            if any(word in text for word in DOWN_WORDS):
                step = number_from(text, 20) or 20
                return [Action("set_brightness", {"entity_id": target.entity_id, "step": -abs(step)})]
            if any(word in text for word in UP_WORDS):
                step = number_from(text, 20) or 20
                return [Action("set_brightness", {"entity_id": target.entity_id, "step": abs(step)})]
            value = number_from(text)
            if value is not None:
                return [Action("set_brightness", {"entity_id": target.entity_id, "value": max(1, min(100, value))})]
        elif len(tied) > 1:
            extra: dict[str, Any] = {}
            if any(word in text for word in DOWN_WORDS):
                extra = {"step": -abs(number_from(text, 20) or 20)}
            elif any(word in text for word in UP_WORDS):
                extra = {"step": abs(number_from(text, 20) or 20)}
            elif number_from(text) is not None:
                extra = {"value": max(1, min(100, number_from(text) or 1))}
            return [_clarify(tied, "set_brightness", extra)]
        # не свет — возможно, это про звук, идём дальше

    # Медиа: «приостанови телевизор», «сделай громче в зале»
    for action, phrases in MEDIA_ACTIONS.items():
        if any(phrase in text for phrase in phrases):
            target, tied = tie_candidates(text, entities, "media_player")
            if target is not None and target.domain == "media_player":
                return [Action("media_control", {"entity_id": target.entity_id, "action": action})]
            if len(tied) > 1:
                # Две колонки в одной комнате: «гугл в спальне» — какая?
                return [_clarify(tied, "media_control", {"media_action": action})]
            return None  # без имени плеера пусть решает модель

    # Вопрос о состоянии
    if any(word in text for word in STATUS_WORDS) or any(
        word in text
        for word in (
            "температур",
            "градус",
            "влажно",
            "сыро",
            "сухо",
            "сушь",
            "углекисл",
            "co2",
            "освещен",
            "жарко",
            "холодно",
        )
    ):
        wants_light = any(word in text for word in ("свет", "лампа", "лампы", "лампоч", "люстра", "освещение"))
        kinds = sensor_kinds(text)
        if not wants_light and kinds:
            sensor = pick_sensor(text, entities)
            if sensor is not None:
                return [Action("get_device_status", {"entity_id": sensor.entity_id})]
            # Спрашивали показание, а нужного датчика нет. Ответить про лампу,
            # в имени которой случайно есть «температура», хуже, чем промолчать.
            return None
        target, tied = tie_candidates(text, entities, "light" if wants_light else None)
        if target is None and len(tied) > 1:
            return [
                Action(
                    "clarify",
                    {
                        "candidates": [item.entity_id for item in tied[:3]],
                        "action": "get_device_status",
                    },
                )
            ]
        if target is not None:
            return [Action("get_device_status", {"entity_id": target.entity_id})]
        # «где горит свет», «какие лампы включены» — спрашивают про весь дом.
        # Но не когда названа комната: «что с свет в зале» — это про зал, не про дом.
        if not place_words(text) and any(
            word in text for word in ("свет", "лампа", "лампы", "лампоч", "освещение", "горит", "горят")
        ):
            return [Action("get_device_status", {"area": "дом", "domain": "light", "state": "on"})]
        return None

    service = None
    if "не нужно чтобы" in text or "не надо чтобы" in text:
        service = "turn_off"
    elif "нужно чтобы" in text or "надо чтобы" in text:
        service = "turn_on"
    elif any(word in text for word in OFF_WORDS):
        service = "turn_off"
    elif any(word in text for word in TOGGLE_WORDS):
        service = "toggle"
    elif any(word in text for word in ON_WORDS):
        service = "turn_on"
    if service is None:
        return None

    # «выключи свет» без комнаты и без имени прибора — это весь дом, как в HA.
    if mentions_light(text) and not place_words(text) and not device_tokens(text, entities):
        arguments = {"entity_id": "all", "area": "дом", "domain": "light", "service": service}
        if delay:
            arguments["delay_min"] = delay
        return [Action("set_device_state", arguments)]

    # «выключи свет в зале» -> сначала ищем свет (или пылесос), потом что угодно
    wants_vac = any(word in text for word in ("пылесос", "уборк"))
    if wants_vac:
        vac_target, vac_tied = tie_candidates(text, entities, "vacuum")
        if vac_target is not None:
            vac_service = "return_to_base" if service == "turn_off" else "start"
            arguments = {"entity_id": vac_target.entity_id, "service": vac_service}
            if delay:
                arguments["delay_min"] = delay
            return [Action("set_device_state", arguments)]
        if len(vac_tied) > 1:
            return [Action("clarify", {"candidates": [item.entity_id for item in vac_tied[:3]], "service": service})]
    domain = "light" if mentions_light(text) else None
    target, tied = tie_candidates(text, entities, domain or "light")
    if target is None:
        # Не лампа: может, это телевизор, розетка или сценарий.
        target, other_tied = tie_candidates(text, entities)
        tied = tied or other_tied
    if target is None and len(tied) > 1:
        # Спорят два живых прибора: спросим, а не угадаем.
        return [Action("clarify", {"candidates": [item.entity_id for item in tied[:3]], "service": service})]
    if target is None:
        # «выключи свет» без комнаты — это весь свет в доме, как в самом Home Assistant.
        # Но если комната названа («потуши свет в зале»), гасить весь дом нельзя:
        # не нашли лампу в этой комнате — пусть разбирается модель.
        if domain == "light" and not place_words(text):
            arguments = {"entity_id": "all", "area": "дом", "domain": "light", "service": service}
            if delay:
                arguments["delay_min"] = delay
            return [Action("set_device_state", arguments)]
        return None
    arguments = {"entity_id": target.entity_id, "service": service}
    if delay:
        arguments["delay_min"] = delay
    actions = [Action("set_device_state", arguments)]

    # «и ещё ...» — вторая команда в той же фразе
    tail = re.split(r"\bи\b|,", text)
    if len(tail) > 1:
        for chunk in tail[1:]:
            second_service = None
            if any(word in chunk for word in OFF_WORDS):
                second_service = "turn_off"
            elif any(word in chunk for word in ON_WORDS):
                second_service = "turn_on"
            if second_service is None:
                continue
            second = pick(chunk, entities, "light" if mentions_light(chunk) else None)
            if second is not None and second.entity_id != target.entity_id:
                actions.append(Action("set_device_state", {"entity_id": second.entity_id, "service": second_service}))
    return actions


NEGATION_WORDS = frozenset({"не", "ни", "нет", "без", "кроме", "нельзя", "неа"})
DOUBT_WORDS = frozenset({
    "почему", "зачем", "когда", "если", "потом", "затем", "позже", "после", "перед", "пока", "пусть",
    "завтра", "послезавтра", "вчера", "вечером", "утром", "ночью", "днем", "днём", "утра", "вечера",
    "ночи", "дня", "понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье",
    "погоди", "подожди", "стой", "стоп", "будильник", "таймер", "напомни", "оставь", "оставить", "кроме",
})
_DURATION = re.compile(r"\bна (?:\S+ ){0,2}?(?:секунд\w*|минут\w*|час\w*|ночь|день|вечер|утро)\b")
_CLOCK_TIME = re.compile(r"\bв (?:\d{1,2}|\S+ (?:часов|часа|час))\b|\b\d{1,2}[:.]\d{2}\b")
_AFTER = re.compile(r"\b(?:через|спустя)\b")


def _delay_ok(text: str) -> bool:
    """«через N минут» — единственный отложенный оборот, который первый этап умеет исполнять."""
    words = text.split()
    if words.count("через") + words.count("спустя") > 1:
        return False
    for index, word in enumerate(words):
        if word not in ("через", "спустя"):
            continue
        value, end = parse_number(words, index + 1)
        unit = words[end] if end < len(words) else ""
        if value is None and unit == "минуту":
            return True
        return value is not None and 0 < value <= 24 * 60 and unit in ("минуту", "минуты", "минут")
    return True


def _doubtful(text: str) -> bool:
    words = text.split()
    wordset = set(words)
    if wordset & NEGATION_WORDS and "чтобы" not in wordset:
        return True  # «не включай», «кроме кухни»; «нужно чтобы…» разбирают шаблоны ниже
    if wordset & DOUBT_WORDS:
        return True
    if _DURATION.search(text) or _CLOCK_TIME.search(text):
        return True
    if _AFTER.search(text) and not _delay_ok(text):
        return True
    return False


def _chunks(text: str) -> list[str]:
    """Части фразы по «и»/запятой, где есть хоть одно значимое слово."""
    parts = [part.strip() for part in re.split(r"\bи\b|,", text)]
    return [part for part in parts if set(part.split()) - FILLER - set(PLACE_PREPOSITIONS)]



def match(
    phrase: str,
    entities: Sequence[Entity],
    aliases: dict[str, str] | None = None,
    _allow_split: bool = True,
) -> list[Action] | None:
    """Вернуть действия, если фраза разбирается шаблоном. Иначе None -> модель.

    Первый этап исполняет мгновенно и без переспроса, поэтому при любом сомнении
    молчит: отрицание («не включай»), «кроме кухни», время («в 7 часов», «завтра»),
    «погоди», будильник — всё это решают модель или облако.
    """
    text = normalize(phrase)
    if not text:
        return None
    if _doubtful(text):
        if set(text.split()) & (NEGATION_WORDS | DOUBT_WORDS) or _CLOCK_TIME.search(text):
            return None
        script = named_script(text, [e for e in entities if e.domain == "script"], entities, aliases or {})
        return script if script and script[0].name == "run_script" else None
    if any(word in text for word in ALL_LIGHT) and len(set(place_words(text)) - {
        "доме", "дом", "квартире", "квартиру", "всем", "всей", "везде"
    }) > 1:
        return None
    actions = _match_unguarded(phrase, entities, aliases, _allow_split)
    if not actions:
        return actions
    whole_house = {"доме", "дом", "квартире", "квартиру", "всем", "всей", "везде"}
    if any(a.arguments.get("entity_id") == "all" for a in actions):
        if set(place_words(text)) - whole_house:
            return None
    targets = sum(max(1, len(a.arguments.get("entity_ids") or [])) for a in actions)
    if len(_chunks(text)) > targets:
        return None
    return actions
