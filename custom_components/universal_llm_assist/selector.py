"""Вероятностный выбор устройства: правила дают кандидатов, модель считает уверенность.

Модель обучается **на доме пользователя**: фразы генерирует `synthetic.py` из имён,
комнат и доменов реестра. Ничего специфичного для чьего-то дома в поставке нет —
плагин, поставленный у другого человека, соберёт свою модель на своих устройствах.

Алгоритм — центроиды по символьным n-граммам (TF-IDF): короткие фразы, устойчивость к
опечаткам и падежам, обучение за доли секунды на чистом Python (sklearn в HA нет), а
решение на фразу — доли миллисекунды.

Из модели берутся не только вероятности, но и уверенность: если лучшая метка не набрала
`p_min` или её отрыв от второй меньше `margin`, ответ недоказан — ассистент переспрашивает.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .decision import ASK_COST, WRONG_COST, decide
from .intents import Entity

GRAM_RANGE = (2, 5)
# Абсолютный пол сходства: ниже него фраза просто не про этот дом.
MIN_SCORE = 0.30
# Отрыв лидера от второго: 1 - second/top. Меньше — значит спорят двое.
MARGIN = 0.12
TOP_GRAMS = 220
MODEL_NAME = "universal_llm_assist.selector.json"


def default_path(config_dir: str | Path | None = None) -> Path:
    """Модель — в каталоге этой установки: чужие веса в поставку не кладём."""
    base = Path(config_dir) if config_dir else Path("/config")
    return base / ".storage" / MODEL_NAME


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def grams(text: str, sizes: tuple[int, int] = GRAM_RANGE) -> list[str]:
    """Символьные n-граммы внутри слов (char_wb): устойчиво к опечаткам и падежам."""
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


def _vector(text: str, idf: dict[str, float]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for gram in grams(text):
        if gram in idf:
            counts[gram] = counts.get(gram, 0) + 1
    values = {
        gram: ((1.0 + math.log(count)) if count > 1 else 1.0) * idf[gram]
        for gram, count in counts.items()
    }
    norm = math.sqrt(sum(value * value for value in values.values())) or 1.0
    return {gram: value / norm for gram, value in values.items()}


def house_hash(entities: Sequence[Entity], area_aliases: dict[str, str] | None = None) -> str:
    """Отпечаток дома: меняются устройства, алиасы или зоны — модель переучивается."""
    parts = sorted(
        f"{item.entity_id}:{item.name}:{item.area or ''}:{','.join(item.voice_aliases)}"
        for item in entities
    )
    if area_aliases:
        parts.append("areas=" + ",".join(f"{k}={v}" for k, v in sorted(area_aliases.items())))
    payload = "v4|" + "|".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def train(
    pairs: Sequence[tuple[str, str]],
    gram_range: tuple[int, int] = GRAM_RANGE,
    top_grams: int = TOP_GRAMS,
) -> dict:
    """Центроиды по классам: сумма tf-idf фраз класса, нормированная на длину."""
    labels = sorted({label for _, label in pairs})
    if not labels or not pairs:
        return {"version": 3, "kind": "centroid", "labels": [], "grams": {}, "idf": {}}
    position = {label: index for index, label in enumerate(labels)}

    documents = [grams(phrase, gram_range) for phrase, _ in pairs]
    df: dict[str, int] = {}
    for document in documents:
        for gram in set(document):
            df[gram] = df.get(gram, 0) + 1
    total = len(documents)
    # Как у TfidfVectorizer: idf = log((1+n)/(1+df)) + 1
    idf = {gram: math.log((1.0 + total) / (1.0 + count)) + 1.0 for gram, count in df.items()}

    centroids: dict[int, dict[str, float]] = {}
    for (phrase, label), document in zip(pairs, documents):
        target = centroids.setdefault(position[label], {})
        counts: dict[str, int] = {}
        for gram in document:
            counts[gram] = counts.get(gram, 0) + 1
        for gram, count in counts.items():
            value = ((1.0 + math.log(count)) if count > 1 else 1.0) * idf[gram]
            target[gram] = target.get(gram, 0.0) + value

    table: dict[str, list[list[float]]] = {}
    for index, weights in centroids.items():
        norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
        kept = sorted(weights.items(), key=lambda item: item[1], reverse=True)[:top_grams]
        for gram, value in kept:
            table.setdefault(gram, []).append([index, round(value / norm, 5)])

    return {
        "version": 3,
        "kind": "centroid",
        "labels": labels,
        "grams": table,
        "idf": {gram: round(value, 5) for gram, value in idf.items()},
        "min_score": MIN_SCORE,
        "margin": MARGIN,
    }


def save(payload: dict, path: Path | str, house: str) -> Path:
    """Собрать модель и записать её в установку с отпечатком дома."""
    payload = {**payload, "house": house}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        pending = Path(tmp.name)
        try:
            json.dump(payload, tmp, ensure_ascii=False, separators=(",", ":"))
            tmp.close()
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    return target


class Selector:
    """Готовая модель: метки, веса n-грамм и пороги уверенности."""

    def __init__(self, path: Path | str | None = None, known: set[str] | None = None) -> None:
        self.labels: list[str] = []
        self.index: dict[str, int] = {}
        self.weights: dict[str, list[list[float]]] = {}
        self.idf: dict[str, float] = {}
        self.kind = "centroid"
        self.min_score = MIN_SCORE
        self.margin = MARGIN
        self.p_min = 0.8
        self.house = None
        self.devices = 0
        if path is None:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        labels = [str(label) for label in data.get("labels") or []]
        if known is not None and labels and not set(labels) <= known:
            # В файле есть приборы, которых в этом доме нет: веса чужие, честнее переучить.
            return
        self.house = data.get("house")
        self.labels = labels
        self.index = {label: position for position, label in enumerate(self.labels)}
        self.weights = data.get("grams") or {}
        self.idf = data.get("idf") or {}
        self.kind = str(data.get("kind") or "centroid")
        self.devices = int(data.get("devices") or 0)
        self.min_score = float(data.get("min_score", MIN_SCORE))
        self.p_min = float(data.get("p_min", 0.8))
        self.intercept = [float(value) for value in data.get("intercept") or []]
        self.margin = float(data.get("margin", MARGIN))

    def __bool__(self) -> bool:
        return bool(self.labels) and bool(self.weights)

    def _scores(self, text: str, allowed: Sequence[str] | None = None) -> list[float]:
        if not self.labels:
            return []
        scores = (
            list(self.intercept)
            if len(getattr(self, "intercept", [])) == len(self.labels)
            else [0.0] * len(self.labels)
        )
        for gram, value in _vector(text, self.idf).items():
            for position, weight in self.weights.get(gram, ()):  # type: ignore[union-attr]
                scores[int(position)] += value * float(weight)
        if allowed is not None:
            allowed_set = set(allowed)
            for position, label in enumerate(self.labels):
                if label not in allowed_set:
                    scores[position] = -1e9
        return scores

    def probabilities(self, text: str, allowed: Sequence[str] | None = None) -> dict[str, float]:
        """Уверенность по меткам: доля сходства. Пусто, если дом не знает эту фразу."""
        scores = self._scores(text, allowed)
        if not scores:
            return {}
        if self.kind == "logistic":
            usable = [value for value in scores if value > -1e8]
            if not usable:
                return {}
            top = max(usable)
            exps = [(math.exp(value - top) if value > -1e8 else 0.0) for value in scores]
            total = sum(exps) or 1.0
            return {label: exps[position] / total for position, label in enumerate(self.labels)}
        live = [value for value in scores if value > 0]
        if not live:
            return {}
        total = sum(live) or 1.0
        return {
            label: (scores[position] / total if scores[position] > 0 else 0.0)
            for position, label in enumerate(self.labels)
        }

    def rank_raw(self, text: str, allowed: Sequence[str] | None = None) -> list[tuple[float, str]]:
        """Сырые сходства (косинус) по меткам — для порогов и отрыва."""
        scores = self._scores(text, allowed)
        return sorted(
            ((scores[position], label) for position, label in enumerate(self.labels) if scores[position] > 0),
            reverse=True,
        )

    def rank(self, text: str, allowed: Sequence[str] | None = None) -> list[tuple[float, str]]:
        table = self.probabilities(text, allowed)
        return sorted(((value, label) for label, value in table.items()), reverse=True)

    def choose(self, text: str, entities: Sequence[Entity]) -> Entity | None:
        """Устройство, если модель уверена; иначе None.

        У режима логистической регрессии (модель, обученная на большом корпусе для
        конкретного дома) уверенность — нормированная вероятность, у центроидов —
        отрыв лидера от второго при достаточном сходстве.
        """
        by_id = {entity.entity_id: entity for entity in entities}
        # A literal entity id is unambiguous. Never approximate a missing numbered id.
        ids = re.findall(r"\b(light|switch|fan|cover|sensor|climate|media_player|script|scene)[. ]([a-z][a-z0-9_]*_[0-9]+)\b", text.lower())
        if ids:
            return by_id.get(".".join(ids[0])) if len(ids) == 1 else None
        if self.kind == "logistic":
            order = self.rank(text, list(by_id))
            if not order:
                return None
            labels = [label for _, label in order]
            probabilities = [value for value, _ in order]
            index = decide(probabilities, ASK_COST, WRONG_COST)
            if index is None:
                return None
            return by_id.get(labels[index])
        order = self.rank_raw(text, list(by_id))
        if not order:
            return None
        best = order[0][0]
        if best < getattr(self, "min_score", MIN_SCORE):
            return None
        # Always include the runner-up. Other plausible devices also carry risk.
        competing = [value for rank, (value, _) in enumerate(order)
                     if rank < 2 or value >= self.min_score]
        if decide(competing, ASK_COST, WRONG_COST) != 0:
            return None
        return by_id.get(order[0][1])


_SELECTOR: Selector | None = None
_SELECTOR_PATH: Path | None = None


_KNOWN: set[str] | None = None


def use(path: Path | str | None, known: set[str] | None = None) -> None:
    """Указать установку: где лежит модель и какие приборы в этом доме есть."""
    global _SELECTOR, _SELECTOR_PATH, _KNOWN
    _SELECTOR_PATH = Path(path) if path is not None else None
    _KNOWN = known
    _SELECTOR = None


def selector() -> Selector:
    """Модель грузится один раз на процесс из пути этой установки."""
    global _SELECTOR
    if _SELECTOR is None:
        _SELECTOR = Selector(_SELECTOR_PATH, _KNOWN)
    return _SELECTOR


def reset() -> None:
    """Сбросить кэш: после переобучения модель надо перечитать."""
    global _SELECTOR
    _SELECTOR = None
