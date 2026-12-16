"""Самообучение быстрых команд.

Если одна и та же фраза снова и снова уходит в модель (локальную или облачную) и модель
каждый раз отвечает одинаковым вызовом, который успешно выполняется, фраза попадает
в список кандидатов. Дальше решает осторожность:

* чтение состояния (get_device_status) включается само — ошибиться нечем;
* всё, что меняет дом (свет, шторы, сценарии), ждёт подтверждения человеком:
  сервис `universal_llm_assist.learned` с действием `approve`.

Пока правило не подтверждено, оно не влияет ни на что. Правило, которое ссылается
на исчезнувшую сущность, не применяется — фраза уходит в модель как раньше.
"""

from __future__ import annotations

import re
import difflib
import json
import time
from typing import Any, Iterable, Mapping, Sequence

# Действия, которые ничего не меняют в доме: их можно выучить без спроса.
READ_ONLY = frozenset({"get_device_status"})
# Сколько раз фраза должна повториться, чтобы стать кандидатом.
THRESHOLD = 3
# Потолок, чтобы файл не рос бесконечно.
MAX_RULES = 500


# Слова, по которым видно, о каком доме идёт речь. Если фраза говорит про свет,
# а модель отвечает про датчик — это ошибка модели, и учить её нельзя.
DOMAIN_WORDS = {
    "light": ("свет", "ламп", "люстр", "освещ", "лент", "ночник"),
    "media_player": ("телевизор", "телик", "тв", "колонк", "музык", "приставк", "плеер"),
    "switch": ("розетк", "чайник", "котел", "обогрев", "вентилятор"),
    "cover": ("штор", "жалюзи", "занавес"),
    "climate": ("кондиционер", "климат", "теплый пол"),
    "vacuum": ("пылесос", "уборк"),
    "script": ("сценарий", "скрипт"),
    "scene": ("сцена", "сцену"),
    "sensor": ("влажн", "температур", "градус", "датчик", "co2", "углекисл", "сыро", "сухо", "сухой"),
}
# Любое слово, по которому фраза говорит о приборе: без него команду не учим.
DEVICE_WORDS = tuple(
    dict.fromkeys(
        word
        for words in DOMAIN_WORDS.values()
        for word in words
    )
) + (
    "увлаж", "вентил", "замок", "замк", "клапан", "кран", "пылес", "штор", "жалюз",
    "колонк", "робот", "очист", "чайник", "розетк", "ламп", "люстр", "подсвет",
)
SENSOR_KINDS = {
    "humidity": ("влажн", "humid", "сыро", "сухо", "сух"),
    "temperature": ("температур", "градус", "temp"),
    "carbon_dioxide": ("углекисл", "co2", "со2", "carbon"),
}


def looks_plausible(phrase: str, actions: Iterable[Sequence[Any]], known: Iterable[str]) -> bool:
    """Похоже ли, что вызов вообще про эту фразу.

    Повтор три раза подряд ничего не доказывает: модель может трижды одинаково ошибиться.
    Поэтому сверяем домен из фразы с доменом прибора в вызове, а для датчиков — ещё и тип.
    """
    text = phrase_key(phrase)
    # «не включай свет» трижды подряд не делает команду «включи свет».
    if re.search(r"\b(?:не|ни|нет|кроме|нельзя)\b", text):
        return False
    # Модель не нашла прибор и написала заглушку (light.unknown) — такое не учим.
    # «all» без слов «весь/дом/везде» — это вся зона или весь дом, а фраза про другое.
    for _, arguments in actions:
        entity = str(arguments.get("entity_id") or "")
        if "unknown" in entity:
            return False
        if entity == "all" and not re.search(r"\b(?:весь|все|всё|дом|везде|всём)\b", text):
            return False
    # Фраза без слов о приборе («цвет» вместо «свет») не дает права учить команду,
    # если только это не сценарий или сцена.
    scripted = any(name == "run_script" or str(arguments.get("scene_id") or "") for name, arguments in actions)
    if not scripted and not any(word in text for word in DEVICE_WORDS):
        return False
    wanted = {
        domain
        for domain, words in DOMAIN_WORDS.items()
        if any(word in text for word in words)
    }
    if not wanted:
        return True
    ids = dict.fromkeys(known)
    for _, arguments in actions:
        entity_id = arguments.get("entity_id") or arguments.get("script_id") or arguments.get("scene_id")
        if not entity_id or entity_id in ("all", "last"):
            continue
        domain = str(entity_id).split(".")[0]
        if domain == "script" and entity_id in ids:
            # A script can control a player or lights and is named accordingly.
            return True
        if domain == "button" and "vacuum" in wanted and entity_id in ids:
            # A dedicated cleaning button (e.g. «Начать уборку») is valid for vacuum/cleaning phrases.
            return True
        if domain in wanted:
            if domain != "sensor":
                return True
            kinds = {
                kind
                for kind, words in SENSOR_KINDS.items()
                if any(word in text for word in words)
            }
            if not kinds:
                return True
            haystack = str(entity_id).lower()
            if any(kind in haystack for kind in kinds):
                return True
            # Спросили влажность, а вызов читает температуру — это ошибка, а не команда.
            return False
        return False
    return True


def duplicate_keys(rules: Iterable[Mapping[str, Any]]) -> list[str]:
    """Ключи правил, которые дублируют другое правило того же содержания.

    Два правила с одинаковыми вызовами и почти одинаковой фразой («включи свет в зале»
    и «включи, пожалуйста, свет в зале») — это один и тот же кэш, просто записанный
    дважды. Оставляем то, где фраза полнее и счётчик больше, остальное — на удаление.
    """
    by_key = {phrase_key(str(rule["phrase"])): rule for rule in rules}
    groups: dict[tuple, list[str]] = {}
    for key, rule in by_key.items():
        # Значения бывают списками («свет в туалете и ванной» — entity_ids), поэтому
        # в ключ идёт JSON-строка: кортеж из списка не хешируется.
        actions = tuple(
            (str(item[0]), json.dumps(dict(item[1]), sort_keys=True, ensure_ascii=False))
            for item in rule.get("actions") or []
        )
        if not actions:
            continue
        groups.setdefault(actions, []).append(key)

    doomed: list[str] = []
    for keys in groups.values():
        if len(keys) < 2:
            continue
        words = {key: set(key.split()) for key in keys}
        keepers: list[str] = []
        counts = {key: int(by_key[key].get("count") or 0) for key in keys}
        for key in sorted(keys, key=lambda item: (len(words[item]), -counts[item])):
            if any(words[key] <= words[other] or words[other] <= words[key] for other in keepers):
                doomed.append(key)
            else:
                keepers.append(key)
    return doomed


# Глаголы, которые меняют смысл на противоположный: «включи» и «выключи» —
# не одна и та же команда, как бы похоже они ни выглядели по буквам.
ON_VERBS = frozenset({"включи", "включить", "включай", "вруби", "запусти", "запустить", "запускай", "начни", "начать", "подними", "открой"})
OFF_VERBS = frozenset({"выключи", "выключить", "выключай", "погаси", "потуши", "отключи", "закрой", "опусти", "останови", "остановить"})

# Порог: слова должны совпасть не меньше чем на две трети, а буквы — почти целиком.
# «Ключи ленту в зале» и «включи ленту в зале» — одна команда, а «включи свет
# в зале» и «включи ленту в зале» — разные, хотя тоже похожи.
SIMILARITY_JACCARD = 0.7
SIMILARITY_LETTERS = 0.8
SIMILARITY_JACCARD_LOOSE = 0.5
SIMILARITY_LETTERS_LOOSE = 0.9


def _polarity(words: Iterable[str]) -> str | None:
    found = set(words)
    on = bool(found & ON_VERBS)
    off = bool(found & OFF_VERBS)
    if on and not off:
        return "on"
    if off and not on:
        return "off"
    return None


# Слова-паразиты, которые не меняют смысл команды: «запусти, пожалуйста, уборку» = «запусти уборку».
LEARNED_FILLERS = frozenset(
    {"пожалуйста", "плиз", "ну", "давай", "сейчас", "слушай", "будь", "добр", "короче", "эй", "а", "же"}
)


_SPOKEN_DIGITS = {
    "один": "1", "одну": "1", "одна": "1", "первый": "1", "первую": "1", "первая": "1",
    "два": "2", "две": "2", "второй": "2", "вторую": "2", "вторая": "2",
    "три": "3", "третий": "3", "третью": "3", "третья": "3",
}


def _digits_for_words(key: str) -> str:
    """«Ленту один» и «ленту 1» — одна фраза: число прописью заменяем цифрой."""
    return " ".join(_SPOKEN_DIGITS.get(word, word) for word in key.split())


def _content_words(key: str) -> list[str]:
    words = [w for w in key.split() if w not in LEARNED_FILLERS]
    return words or key.split()


def similarity(left: str, right: str) -> float:
    """Насколько две фразы — одна и та же команда.

    Считаем по словам (совпадающая часть, порог 70%) и по буквам (80% — устойчивость
    к окончаниям и ошибкам распознавания речи), игнорируя вежливые слова-паразиты.
    Противоположные глаголы и отрицания разводят фразы намеренно.
    """
    first, second = _digits_for_words(phrase_key(left)), _digits_for_words(phrase_key(right))
    if not first or not second:
        return 0.0
    if first == second:
        return 1.0
    clean_first = " ".join(_content_words(first))
    clean_second = " ".join(_content_words(second))
    if clean_first == clean_second:
        return 1.0
    words_first, words_second = set(clean_first.split()), set(clean_second.split())
    if ("не" in set(first.split())) != ("не" in set(second.split())) or re.findall(r"\d+", first) != re.findall(r"\d+", second):
        return 0.0
    polarity_first, polarity_second = _polarity(words_first), _polarity(words_second)
    if polarity_first and polarity_second and polarity_first != polarity_second:
        return 0.0
    # Мягкое совпадение слов с учётом ошибок ASR (70-80% букв в слове).
    matched = 0
    for wf in words_first:
        if wf in words_second or any(
            len(wf) >= 4 and len(ws) >= 4 and difflib.SequenceMatcher(None, wf, ws).ratio() >= 0.78
            for ws in words_second
        ):
            matched += 1
    union_size = len(words_first) + len(words_second) - matched
    shared = matched / union_size if union_size else 0.0
    letters = difflib.SequenceMatcher(None, clean_first, clean_second).ratio()
    if shared >= SIMILARITY_JACCARD and letters >= SIMILARITY_LETTERS:
        return max(shared, letters)
    if shared >= SIMILARITY_JACCARD_LOOSE and letters >= SIMILARITY_LETTERS_LOOSE:
        return max(shared, letters)
    return 0.0


def phrase_key(text: str) -> str:
    """Одинаковые по смыслу фразы должны совпадать: регистр, ё, пунктуация, пробелы."""
    cleaned = text.lower().replace("ё", "е")
    for mark in ".,!?;:—–-«»\"'()":
        cleaned = cleaned.replace(mark, " ")
    return " ".join(cleaned.split())


def actions_key(actions: Iterable[Sequence[Any]]) -> str:
    """Устойчивый отпечаток набора вызовов, чтобы сравнивать ответы модели."""
    parts: list[str] = []
    for item in actions:
        name, arguments = item[0], item[1]
        args = ",".join(f"{key}={arguments[key]!r}" for key in sorted(arguments))
        parts.append(f"{name}({args})")
    return " | ".join(parts)


class LearnedRules:
    """Хранилище выученных фраз. Без Home Assistant: чистые данные и правила."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self._rules: dict[str, dict[str, Any]] = dict(data or {})
        self.dirty = False

    # --- данные -------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        return self._rules

    def rules(self, status: str | None = None) -> list[dict[str, Any]]:
        items = list(self._rules.values())
        if status is not None:
            items = [item for item in items if item["status"] == status]
        return sorted(items, key=lambda item: (-item["count"], item["phrase"]))

    def entity_ids(self) -> set[str]:
        """Все сущности, к которым обращаются выученные фразы.

        Их нельзя терять при любом отборе: выученная команда обязана остаться рабочей.
        """
        found: set[str] = set()
        for rule in self._rules.values():
            for action in rule.get("actions") or []:
                if not action:
                    continue
                arguments = action[1] if len(action) > 1 else {}
                for key in ("entity_id", "entity_ids", "script_id", "scene_id"):
                    value = arguments.get(key) if isinstance(arguments, dict) else None
                    if isinstance(value, str) and value not in ("all", "last"):
                        found.add(value)
                    elif isinstance(value, list):
                        found.update(str(item) for item in value if item not in ("all", "last"))
        return found

    # --- обучение -----------------------------------------------------
    def record(
        self,
        phrase: str,
        actions: Sequence[Sequence[Any]],
        known_entities: Iterable[str],
    ) -> str | None:
        """Запомнить удачный вызов модели. Возвращает статус правила, если что-то изменилось."""
        if not actions:
            return None
        if not self._entities_ok(actions, known_entities):
            return None
        if not looks_plausible(phrase, actions, known_entities):
            return None
        key = phrase_key(phrase)
        if len(key.split()) < 2 and not (key and all(a[0] == "run_script" for a in actions)):
            return None
        # Тот же смысл другими словами — то же правило: «ключи ленту в зале».
        key = self._find_key(phrase) or key
        signature = actions_key(actions)
        rule = self._rules.get(key)
        now = time.time()
        if rule is None:
            rule = {
                "phrase": phrase,
                "actions": [[item[0], dict(item[1])] for item in actions],
                "signature": signature,
                "count": 1,
                "status": "watching",
                "first_seen": now,
                "last_seen": now,
            }
            self._rules[key] = rule
            self._trim()
            self.dirty = True
            return "watching"
        rule["last_seen"] = now
        if rule["signature"] != signature:
            # Модель отвечает по-разному — учить нечему, счётчик начинается заново.
            rule["actions"] = [[item[0], dict(item[1])] for item in actions]
            rule["signature"] = signature
            rule["explicit"] = 0
            rule["count"] = 1
            rule["status"] = "watching"
            self.dirty = True
            return "watching"
        rule["count"] += 1
        self.dirty = True
        if rule["count"] >= THRESHOLD and rule["status"] == "watching":
            read_only = all(item[0] in READ_ONLY for item in rule["actions"])
            rule["status"] = "active" if read_only else "pending"
            self.dirty = True
            return rule["status"]
        return None

    def confirm(
        self,
        phrase: str,
        actions: Sequence[Sequence[Any]],
        known_entities: Iterable[str],
    ) -> str | None:
        """Человек сказал «верно»: три подтверждения — и правило работает.

        Отличается от `record` тем, что не требует отдельного сервиса-подтверждения:
        за правильность поручился сам хозяин дома, а не совпадение с именем прибора.
        """
        known = list(known_entities)
        if not actions or not self._entities_ok(actions, known) or not looks_plausible(phrase, actions, known):
            return None
        self.record(phrase, actions, known)
        key = self._find_key(phrase) or phrase_key(phrase)
        rule = self._rules.get(key)
        if rule is None or rule["signature"] != actions_key(actions):
            return None
        rule["explicit"] = rule.get("explicit", 0) + 1
        self.dirty = True
        if rule["explicit"] >= THRESHOLD:
            rule["status"] = "active"
        return rule["status"]

    def unconfirm(self, phrase: str) -> str | None:
        """После отказа правило требует повторной проверки."""
        key = self._find_key(phrase) or phrase_key(phrase)
        rule = self._rules.get(key)
        if rule is None:
            return None
        rule.update(count=0, explicit=0, status="watching")
        self.dirty = True
        return "watching"

    def clear(self) -> int:
        """Сбросить всё выученное и начать с чистого листа."""
        count = len(self._rules)
        self._rules.clear()
        self.dirty = count > 0
        return count

    def drop_invalid(self, known_entities: Iterable[str]) -> int:
        """Убрать правила, которые ссылаются на исчезнувшие сущности."""
        ids = set(known_entities)
        gone = [
            key
            for key, rule in self._rules.items()
            if not self._entities_ok([(item[0], item[1]) for item in rule["actions"]], ids)
        ]
        for key in gone:
            del self._rules[key]
        self.dirty = self.dirty or bool(gone)
        return len(gone)

    def replace(self, phrase: str, actions: Sequence[Sequence[Any]], active: bool) -> bool:
        """Переписать правило свежим ответом модели: старый вызов был неверным."""
        rule = self._rules.get(phrase_key(phrase))
        if rule is None or not actions:
            return False
        signature = actions_key(actions)
        if rule["signature"] == signature and (active or rule["status"] != "active"):
            return False
        rule.update(count=0, explicit=0)
        rule["actions"] = [[item[0], dict(item[1])] for item in actions]
        rule["signature"] = signature
        rule["status"] = "active" if active else "pending"
        rule["fixed_at"] = time.time()
        self.dirty = True
        return True

    def approve(self, phrase: str) -> bool:
        key = phrase_key(phrase)
        rule = self._rules.get(key)
        if rule is None:
            return False
        rule["status"] = "active"
        rule["explicit"] = max(int(rule.get("explicit") or 0), THRESHOLD)
        self.dirty = True
        return True

    def upsert(
        self,
        phrase: str,
        actions: Sequence[Sequence[Any]],
        *,
        old_phrase: str | None = None,
        active: bool = True,
    ) -> dict[str, Any]:
        """Вручную создать или отредактировать правило — сразу работает на первом шаге."""
        cleaned = " ".join(str(phrase or "").split())
        key = phrase_key(cleaned)
        if not key:
            raise ValueError("Пустая фраза")
        if not actions:
            raise ValueError("Не указано действие")
        old_key = phrase_key(old_phrase) if old_phrase else None
        existing = self._rules.get(old_key) if old_key else self._rules.get(key)
        if old_key and old_key != key:
            self._rules.pop(old_key, None)
        now = time.time()
        normalized_actions = [[str(item[0]), dict(item[1])] for item in actions]
        rule = {
            "phrase": cleaned,
            "actions": normalized_actions,
            "signature": actions_key(normalized_actions),
            "count": max(int((existing or {}).get("count") or 0), THRESHOLD),
            "explicit": max(int((existing or {}).get("explicit") or 0), THRESHOLD),
            "status": "active" if active else "pending",
            "manual": True,
            "first_seen": (existing or {}).get("first_seen", now),
            "last_seen": now,
        }
        self._rules[key] = rule
        self._trim()
        self.dirty = True
        return rule

    def search(self, query: str, status: str | None = None) -> list[dict[str, Any]]:
        """Найти правила по куску фразы, имени прибора или вызова.

        Нужно, чтобы в панели можно было отыскать команду, которая срабатывает неверно,
        и удалить именно её.
        """
        needle = " ".join(str(query or "").lower().split())
        items = self.rules(status)
        if not needle:
            return items
        found: list[dict[str, Any]] = []
        for item in items:
            haystack = " ".join(
                [
                    str(item.get("phrase") or ""),
                    actions_key(item.get("actions") or []),
                    " ".join(
                        str(arguments.get("entity_id") or "")
                        for _, arguments in (item.get("actions") or [])
                    ),
                ]
            ).lower()
            if needle in haystack:
                found.append(item)
        return found

    def forget_keys(self, keys: Iterable[str]) -> int:
        """Удалить правила по нормализованным ключам."""
        removed = 0
        for key in keys:
            if self._rules.pop(key, None) is not None:
                removed += 1
        return removed

    def drop_duplicates(self) -> int:
        """Склеить правила-близнецы: та же команда, та же фраза другими словами.

        «Ключи ленту в зале» и «включи ленту в зале» — одна команда. Счётчики
        складываются, статус берётся строже: если хоть одно правило было active,
        склеенное тоже active. Вызовы должны совпадать, иначе склеивать нечего.
        """
        removed = self.forget_keys(duplicate_keys(self._rules.values()))
        merged = 0
        keys = list(self._rules)
        for index, left in enumerate(keys):
            if left not in self._rules:
                continue
            for right in keys[index + 1 :]:
                if right not in self._rules:
                    continue
                if similarity(left, right) <= 0:
                    continue
                first, second = self._rules[left], self._rules[right]
                if first.get("signature") != second.get("signature"):
                    continue
                survivor = left if first.get("count", 1) >= second.get("count", 1) else right
                other = right if survivor == left else left
                keep, drop = self._rules[survivor], self._rules[other]
                keep["explicit"] = int(keep.get("explicit", 0)) + int(drop.get("explicit", 0))
                keep["count"] = int(keep.get("count", 1)) + int(drop.get("count", 1))
                if drop.get("status") == "active":
                    keep["status"] = "active"
                keep["first_seen"] = min(keep.get("first_seen", 0), drop.get("first_seen", 0))
                keep["last_seen"] = max(keep.get("last_seen", 0), drop.get("last_seen", 0))
                self._rules.pop(other, None)
                merged += 1
        if merged:
            self.dirty = True
        return removed + merged

    def forget(self, phrase: str) -> bool:
        key = phrase_key(phrase)
        if key not in self._rules:
            return False
        del self._rules[key]
        self.dirty = True
        return True

    # --- применение ---------------------------------------------------
    def _find_key(self, phrase: str) -> str | None:
        """Ключ правила: точный, иначе самый похожий из уже записанных."""
        key = phrase_key(phrase)
        if key in self._rules:
            return key
        best_key, best_score = None, 0.0
        for known in self._rules:
            score = similarity(phrase, known)
            if score > best_score:
                best_key, best_score = known, score
        return best_key if best_score > 0 else None

    def lookup(self, phrase: str, known_entities: Iterable[str]) -> list[tuple[str, dict]] | None:
        """Готовые вызовы, если фраза выучена и правило безопасно применить."""
        key = self._find_key(phrase)
        rule = self._rules.get(key) if key is not None else None
        if rule is None or rule["status"] != "active":
            return None
        actions = [(item[0], dict(item[1])) for item in rule["actions"]]
        if not self._entities_ok(actions, known_entities):
            return None
        return actions

    # --- служебное ----------------------------------------------------
    @staticmethod
    def _entities_ok(actions: Iterable[Sequence[Any]], known: Iterable[str]) -> bool:
        ids = set(known)
        for _, arguments in actions:
            if "entity_ids" in arguments:
                targets = arguments["entity_ids"]
                if not isinstance(targets, list) or not targets or any(i not in ids for i in targets):
                    return False
            for name in ("entity_id", "script_id", "scene_id"):
                value = arguments.get(name)
                if value in (None, "all", "last"):
                    continue
                if value not in ids:
                    return False
        return True

    def _trim(self) -> None:
        if len(self._rules) <= MAX_RULES:
            return
        ordered = sorted(self._rules.items(), key=lambda item: item[1]["last_seen"])
        for key, _ in ordered[: len(self._rules) - MAX_RULES]:
            del self._rules[key]
