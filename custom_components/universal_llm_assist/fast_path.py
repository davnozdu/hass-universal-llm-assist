"""Мгновенный разбор простых команд без модели.

Идея: половина фраз — это шаблон («выключи свет в зале», «громче», «какая
температура в спальне»). Такие выполняем сразу, детерминированно, за микросекунды.
Модель спрашиваем только если шаблон не сработал — она и так наша страховка
на свободные формулировки.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .intents import Action, Entity
from .selector import selector as statistical_selector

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
)
OFF_WORDS = (
    "выключи", "выключ", "выкл", "выклю", "погаси", "погас", "отключи", "отключ",
    "выруби", "выруб", "потуши", "потуш", "выкючи", "выключите", "закрой", "гаси",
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


def number_from(text: str, default: int | None = None) -> int | None:
    """«тридцать», «30%», «30 процентов» -> 30."""
    digits = re.search(r"(\d{1,3})", text)
    if digits:
        return int(digits.group(1))
    for word, value in NUMBERS.items():
        if word in text:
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
}


# Слова, которые не выделяют конкретный прибор: по одному «свет» нельзя понять, какая лампа.
GENERIC = {"свет", "лампа", "лампы", "люстра", "освещение", "светильник"}


def aliases(entity: Entity) -> list[str]:
    """Все слова, по которым человек может назвать это устройство."""
    words: list[str] = []
    if entity.name:
        words.append(normalize(entity.name))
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
    if entity.area:
        # Комната как отдельное слово + домен: «кухня light». `explains` смотрит слова
        # по отдельности, поэтому «в кухне» находится, а счёт не раздувается.
        words.append(f"{normalize(entity.area)} {entity.domain}")
    seen: list[str] = []
    for word in words:
        clean = normalize(word)
        if len(clean) > 2 and clean not in seen:
            seen.append(clean)
    return seen


def stem(word: str) -> str:
    """Отрезает окончание: «спальня», «спальне», «спальни» дают один корень."""
    return word[:-2] if len(word) > 4 else word


def word_hit(alias_word: str, phrase_words: set[str]) -> bool:
    """Слово названия совпало с каким-то словом фразы (по корню)."""
    if len(alias_word) < 3:
        return alias_word in phrase_words
    root = stem(alias_word)
    return any(word == alias_word or word.startswith(root) for word in phrase_words)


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
        "полную", "половину",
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


ACTION_FORMS = frozenset(
    {str(word).lower() for word in ON_WORDS + OFF_WORDS + STATUS_WORDS + tuple(MEDIA_WORDS)}
)
STATUS_PHRASES = ("что с", "как дела", "как делишки", "что происходит", "что там с")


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


def area_hit(entity: Entity, token: str) -> bool:
    """Комната из фразы — по полю area устройства (а не по имени/id)."""
    if not entity.area or token in GENERIC:
        return False
    return word_hit(normalize(entity.area), {token})


def explains(entity: Entity, token: str) -> bool:
    """Устройство объясняет слово фразы: «ванной» — по названию или комнате."""
    if token in GENERIC:
        return False
    return any(word_hit(word, {token}) for word in aliases(entity))


def device_tokens(phrase: str, entities: Sequence[Entity]) -> set[str]:
    """Слова фразы, которые называют прибор: без места, служебных и общих слов."""
    words = set(phrase.split()) - set(place_words(phrase)) - FILLER - GENERIC
    return {word for word in words if any(explains(entity, word) for entity in entities)}


def explained_tokens(entity: Entity, words: set[str]) -> set[str]:
    """Какие слова фразы это устройство объясняет своим названием."""
    return {word for word in words if explains(entity, word)}


# Слово во фразе -> что должно быть в entity_id: «ночник» — это не люстра.
KIND_HINTS = {
    "ночник": ("nightlight",),
    "ночная лампа": ("nightlight",),
}


# Чем можно управлять. Датчик — нельзя: «переключи подсветку» не должен
# отправить turn_on датчику движения.
CONTROLLABLE = frozenset(
    {
        "light", "switch", "cover", "fan", "climate", "humidifier", "media_player",
        "script", "scene", "vacuum", "lock", "valve", "water_heater", "input_boolean",
        "remote", "siren", "camera",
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


def tie_candidates(
    phrase: str, entities: Sequence[Entity], domain: str | None = None
) -> tuple[Entity | None, list[Entity]]:
    """Победитель и спорящие с ним на равных. Второй список — для уточнения."""
    words = set(phrase.split())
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
    if places:
        in_place = [entity for entity in pool if all(explains(entity, place) for place in places)]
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

    # «свет/лампа/люстра» без слова «ночник» — это не ночник, но только если есть выбор:
    # в комнате, где кроме ночника ничего нет, ночник и есть ответ.
    if "ночник" not in phrase and any(
        word in phrase for word in ("лампа", "лампу", "люстра", "люстру", "свет")
    ):
        other = [entity for entity in pool if "nightlight" not in entity.entity_id]
        if other:
            pool = other

    # Слово фразы живёт только в другом домене («телевизор» среди ламп): пул не тот,
    # решать по нему нельзя — пусть попробует общий проход или модель. Но если слово
    # объясняет устройство того же домена («подсветка» — лента в другой комнате),
    # это не повод молчать: комнату из фразы такие слова не отменяют.
    if places or domain is not None:
        pool_domains = {entity.domain for entity in pool}
        outside = set()
        for word in words - set(places) - FILLER - GENERIC:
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
        if len(top) > 1:
            # Статистика тоже не уверена: «свет в туалете» — лампа или ночник? Спросим.
            return None, top
        return None, []
    winner = top[0]

    # Правила выбрали одно, модель уверенно — другое: покажем оба и спросим.
    allowed = [entity for entity in pool if not domain or entity.domain == domain]
    guess = statistical_selector().choose(phrase, allowed)
    if guess is not None and guess.entity_id != winner.entity_id:
        return None, [winner, guess]

    # Фраза назвала слово, которое объясняет другой прибор, а победитель — нет:
    # «телевизор Sony» не должен уехать на первый попавшийся телевизор.
    own = explained_tokens(winner, words)
    for entity in pool:
        if entity is winner:
            continue
        extra = explained_tokens(entity, words) - own - FILLER
        if extra:
            return None, [winner, entity]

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
    root = area.lower().rstrip("аяыио")
    return len(root) >= 3 and root in text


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

    Комната из фразы — жёсткое условие. Если в названной комнате нужного измерения нет,
    честнее промолчать, чем ответить про температуру системы на NAS или увлажнитель.
    """
    wanted = sensor_kinds(text)
    rooms = {entity.area for entity in entities if entity.area and room_hit(entity.area, text)}
    candidates = [
        entity
        for entity in entities
        if entity.domain == "sensor"
        and (not wanted or any(kind in f"{entity.entity_id} {entity.name}".lower() for kind in wanted))
    ]
    if rooms:
        in_room = [entity for entity in candidates if entity.area in rooms]
        if not in_room:
            return None
        candidates = in_room
    elif mentions_place(text) and any(entity.area for entity in candidates):
        # Фраза называет место, но такой комнаты в доме нет: отвечать датчиком
        # без комнаты (температура системы NAS) — это выдумка.
        return None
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


def match(phrase: str, entities: Sequence[Entity]) -> list[Action] | None:
    """Вернуть действия, если фраза разбирается шаблоном. Иначе None -> модель."""
    text = normalize(phrase)
    if not text:
        return None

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

    # Сценарии: «запусти Москва 24 в зале»
    if any(verb in text for verb in SCRIPT_VERBS):
        script = pick(text, entities, "script")
        if script is not None and script.domain == "script":
            return [Action("run_script", {"script_id": script.entity_id})]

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
                return [_clarify(tied, "media_control", {"action": action})]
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
    if "свет" in text and not place_words(text) and not device_tokens(text, entities):
        arguments = {"entity_id": "all", "area": "дом", "domain": "light", "service": service}
        if delay:
            arguments["delay_min"] = delay
        return [Action("set_device_state", arguments)]

    # «выключи свет в зале» -> сначала ищем свет, потом что угодно
    domain = "light" if "свет" in text else None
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
            second = pick(chunk, entities, "light" if "свет" in chunk else None)
            if second is not None and second.entity_id != target.entity_id:
                actions.append(Action("set_device_state", {"entity_id": second.entity_id, "service": second_service}))
    return actions
