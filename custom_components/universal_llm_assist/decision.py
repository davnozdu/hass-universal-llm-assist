"""Решение «действовать или спросить»: байесовский риск вместо порога на глаз.

Вероятности даёт модель выбора устройства, а что с ними делать — вопрос цены ошибки.
Действовать стоит, только если ожидаемый ущерб меньше цены одного лишнего вопроса:

    риск(действовать) = (1 - p) * стоимость_ошибки
    риск(спросить)    = цена_вопроса

Отсюда порог p > 1 - цена_вопроса / стоимость_ошибки. Это и есть «теория игр» в
миниатюре: мы сравниваем не уверенность с константой, а два исхода по их цене.
"""

from __future__ import annotations

from collections.abc import Sequence

# Доля «цены вопроса» от цены ошибки. Замер на 400 живых фразах:
#   0.05–0.25 → 91% верно, 8% переспрос, 0.8% чужой прибор;
#   0.35      → 92% верно, 6% переспрос, 2.2% чужой.
# Лишние два процента ошибок не стоят двух процентов вопросов, поэтому 0.2.
ASK_COST = 0.2
WRONG_COST = 1.0


def threshold(ask_cost: float = ASK_COST, wrong_cost: float = WRONG_COST) -> float:
    """Минимальная вероятность лидера, при которой выгодно действовать."""
    if wrong_cost <= 0:
        return 1.0
    value = 1.0 - max(0.0, ask_cost) / wrong_cost
    return min(1.0, max(0.0, value))


def decide(
    probabilities: Sequence[float],
    ask_cost: float = ASK_COST,
    wrong_cost: float = WRONG_COST,
) -> int | None:
    """Индекс победителя, если действовать выгоднее, чем переспросить."""
    total = sum(value for value in probabilities if value > 0)
    if total <= 0:
        return None
    best = max(range(len(probabilities)), key=lambda index: probabilities[index])
    confidence = probabilities[best] / total
    if ask_cost >= wrong_cost:
        # Вопрос стоит не меньше ошибки — спрашивать всегда выгоднее.
        return None
    if confidence > threshold(ask_cost, wrong_cost):
        return best
    return None


def risk_of_acting(
    probabilities: Sequence[float],
    index: int,
    wrong_cost: float = WRONG_COST,
) -> float:
    """Ожидаемый ущерб от действия на конкретном приборе."""
    total = sum(value for value in probabilities if value > 0)
    if total <= 0:
        return wrong_cost
    return (1.0 - probabilities[index] / total) * wrong_cost
