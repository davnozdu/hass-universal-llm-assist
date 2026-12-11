"""Вероятностный выбор устройства: наивный байес по корням слов.

Правила («место из фразы», «ночник против люстры») отсекают заведомо чужие приборы,
а когда правила не различают двух кандидатов, решает статистика: у каждой метки
складываются вклады слов, и берётся отрыв первой метки от второй. Маленький отрыв —
признак «не знаю»: тогда ассистент переспрашивает, а не угадывает.

Веса лежат рядом в `data/selector.json` (обучает `tools/train_selector.py`).
Никаких зависимостей: перемножение логарифмов на двух сотнях меток — микросекунды.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from .intents import Entity

MODEL_PATH = Path(__file__).with_name("data") / "selector.json"
# Отрыв лидера от второго места, ниже которого выбор считается недоказанным.
MARGIN = 1.5

FILLER = frozenset(
    {
        "плиз", "пожалуйста", "будь", "добр", "сейчас", "ну", "ээ", "короче", "быстро",
        "что", "с", "как", "дела", "мне", "не", "нужно", "чтобы", "а", "эй", "так",
        "слушай", "давай", "уже", "это", "все", "весь", "всю", "только", "пока",
        "сделай", "поставь", "можно", "надо", "хочу", "еще", "ещё", "тут", "там",
    }
)
PLACE_PREPS = frozenset({"в", "во", "на"})
SUFFIXES = (
    "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ий", "ый", "ой",
    "ая", "ое", "ые", "ов", "ев", "ах", "ях", "ам", "ям", "ом", "ем",
    "ы", "и", "а", "я", "о", "е", "у", "ю", "ь",
)


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Грубый корень: «спальне/спальня/спальни» -> «спальн»."""
    for suffix in SUFFIXES:
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def features(phrase: str) -> list[str]:
    """Слова фразы корнями; место помечается отдельно: «место:зал»."""
    words = normalize(phrase).split()
    result: list[str] = []
    for index, word in enumerate(words):
        if word in PLACE_PREPS:
            if index + 1 < len(words):
                result.append("место:" + stem(words[index + 1]))
            continue
        if word in FILLER or len(word) < 3:
            continue
        result.append(stem(word))
    return result


class Selector:
    """Готовая модель: метки, приоры и вклады слов."""

    def __init__(self, path: Path | str = MODEL_PATH) -> None:
        self.labels: list[str] = []
        self.prior: list[float] = []
        self.tokens: dict[str, list[list[float]]] = {}
        self.index: dict[str, int] = {}
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.labels = list(data.get("labels") or [])
        self.prior = [float(value) for value in data.get("prior") or []]
        self.tokens = data.get("tokens") or {}
        self.index = {label: position for position, label in enumerate(self.labels)}

    def __bool__(self) -> bool:
        return bool(self.labels)

    def rank(self, text: str, allowed: Sequence[str] | None = None) -> list[tuple[float, str]]:
        """Метки по убыванию вклада; `allowed` сужает до разрешённых устройств."""
        scores = list(self.prior)
        for token in set(features(text)):
            for position, weight in self.tokens.get(token, ()):
                scores[int(position)] += float(weight)
        allowed_set = set(allowed) if allowed is not None else None
        order = [
            (score, self.labels[position])
            for position, score in enumerate(scores)
            if allowed_set is None or self.labels[position] in allowed_set
        ]
        order.sort(reverse=True)
        return order

    def choose(self, text: str, entities: Sequence[Entity], margin: float = MARGIN) -> Entity | None:
        """Устройство, если отрыв лидера достаточный; иначе None."""
        if not self.labels:
            return None
        by_id = {entity.entity_id: entity for entity in entities}
        order = self.rank(text, list(by_id))
        if not order:
            return None
        if len(order) > 1 and order[0][0] - order[1][0] < margin:
            return None
        return by_id.get(order[0][1])


_SELECTOR: Selector | None = None


def selector() -> Selector:
    """Модель грузится один раз на процесс."""
    global _SELECTOR
    if _SELECTOR is None:
        _SELECTOR = Selector()
    return _SELECTOR


def log_likelihood_gap(text: str, label: str) -> float:
    """Отрыв метки от второй по величине — для отладки и порогов."""
    order = selector().rank(text)
    if not order:
        return 0.0
    for position, (score, name) in enumerate(order):
        if name == label:
            nxt = order[1][0] if len(order) > 1 else score
            return score - nxt
    return 0.0
