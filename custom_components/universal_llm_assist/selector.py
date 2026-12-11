"""Вероятностный выбор устройства: правила дают кандидатов, модель считает вероятности.

Правила («место из фразы», «ночник против люстры», «второй» → `_2`, датчик — не цель)
сужают список до правдоподобных приборов. Дальше решает модель, обученная на корпусе
фраз: логистическая регрессия по символьным n-граммам. Разреженные веса на короткую
фразу — доли миллисекунды, поэтому первый шаг остаётся мгновенным.

Из модели берутся не только вероятности, но и уверенность: если лучшая метка не набрала
`p_min` или её отрыв от второй меньше `margin`, ответ недоказан — ассистент
переспрашивает, а не угадывает.

Веса лежат рядом в `data/selector.json`, обучает их `tools/train_selector.py`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from .intents import Entity

MODEL_PATH = Path(__file__).with_name("data") / "selector.json"
# Пороги подобраны на отложенной части корпуса: ~99.7% точности при ~95% решённых фраз.
P_MIN = 0.80
MARGIN = 0.10
GRAM_RANGE = (2, 5)


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def grams(text: str, sizes: tuple[int, int] = GRAM_RANGE) -> list[str]:
    """Символьные n-граммы внутри слов (char_wb): устойчиво к опечаткам и падежам.

    Важно: только нижний регистр и пробелы — ровно так же, как `TfidfVectorizer` при
    обучении. Любая «чистка» пунктуации здесь разъедет признаки с весами модели.
    """
    low, high = sizes
    result: list[str] = []
    for word in text.lower().split():
        padded = f" {word} "
        for size in range(low, high + 1):
            if len(padded) < size:
                continue
            for start in range(len(padded) - size + 1):
                result.append(padded[start : start + size])
    return result


def _softmax(values: list[float]) -> list[float]:
    top = max(values) if values else 0.0
    exps = [math.exp(value - top) for value in values]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


class Selector:
    """Готовая модель: метки, веса n-грамм и пороги уверенности."""

    def __init__(self, path: Path | str = MODEL_PATH) -> None:
        self.labels: list[str] = []
        self.index: dict[str, int] = {}
        self.intercept: list[float] = []
        self.weights: dict[str, list[list[float]]] = {}
        self.idf: dict[str, float] = {}
        self.p_min = P_MIN
        self.margin = MARGIN
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.labels = list(data.get("labels") or [])
        self.index = {label: position for position, label in enumerate(self.labels)}
        self.intercept = [float(value) for value in data.get("intercept") or []]
        self.weights = data.get("grams") or {}
        self.idf = data.get("idf") or {}
        self.p_min = float(data.get("p_min", P_MIN))
        self.margin = float(data.get("margin", MARGIN))

    def __bool__(self) -> bool:
        return bool(self.labels) and bool(self.weights)

    def probabilities(self, text: str, allowed: Sequence[str] | None = None) -> dict[str, float]:
        """Вероятности меток; `allowed` сужает пространство ответов."""
        if not self.labels:
            return {}
        scores = list(self.intercept) if len(self.intercept) == len(self.labels) else [0.0] * len(self.labels)
        counts: dict[str, int] = {}
        for gram in grams(text):
            if gram in self.weights:
                counts[gram] = counts.get(gram, 0) + 1
        # Как у TfidfVectorizer по умолчанию: tf-idf и нормировка вектора на его длину.
        values = {
            gram: ((1.0 + math.log(count)) if count > 1 else 1.0) * self.idf.get(gram, 1.0)
            for gram, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in values.values())) or 1.0
        for gram, value in values.items():
            for position, weight in self.weights[gram]:
                scores[int(position)] += (value / norm) * float(weight)
        if allowed is not None:
            allowed_set = set(allowed)
            if not any(label in allowed_set for label in self.labels):
                return {}
            for position, label in enumerate(self.labels):
                if label not in allowed_set:
                    scores[position] = -1e9
        probabilities = _softmax(scores)
        return {label: probabilities[position] for position, label in enumerate(self.labels)}

    def rank(self, text: str, allowed: Sequence[str] | None = None) -> list[tuple[float, str]]:
        table = self.probabilities(text, allowed)
        return sorted(((value, label) for label, value in table.items()), reverse=True)

    def choose(self, text: str, entities: Sequence[Entity]) -> Entity | None:
        """Устройство, если модель уверена; иначе None."""
        by_id = {entity.entity_id: entity for entity in entities}
        order = self.rank(text, list(by_id))
        if not order:
            return None
        if order[0][0] < self.p_min:
            return None
        if len(order) > 1 and order[0][0] - order[1][0] < self.margin:
            return None
        return by_id.get(order[0][1])


_SELECTOR: Selector | None = None


def selector() -> Selector:
    """Модель грузится один раз на процесс."""
    global _SELECTOR
    if _SELECTOR is None:
        _SELECTOR = Selector()
    return _SELECTOR
