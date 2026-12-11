"""Бюджет времени на один разбор фразы.

Правила и выученные команды отвечают мгновенно и в бюджет не упираются. Бюджет нужен
для модели: слабый сервер может считать 10–20 секунд, и без потолка ассистент просто
молчит, а пользователь не понимает, слушает его кто-то или нет. Поэтому у разбора есть
дедлайн: не успел — отвечаем «не понял» (или отдаём облаку, если он настроен).

Бюджет — настройка, а не константа: на Celeron его поднимают, на нормальном железе
держат низким, чтобы голосовой ответ не запаздывал.
"""

from __future__ import annotations

import time
from typing import Any

# Замеренный тёплый разбор на Celeron N5095: 1.3–2.0 с вместе с ответом голосом.
# 3 секунды оставляют запас на длинную фразу и не заставляют ассистента молчать.
DEFAULT_BUDGET = 3.0
MIN_BUDGET = 2.0
MAX_BUDGET = 60.0


def clamp_budget(value: Any) -> float:
    """Привести значение из настроек к разумному числу секунд."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_BUDGET
    if seconds != seconds:  # NaN
        return DEFAULT_BUDGET
    return max(MIN_BUDGET, min(MAX_BUDGET, round(seconds, 1)))


class Deadline:
    """Сколько ещё можно ждать модель."""

    def __init__(self, seconds: Any = DEFAULT_BUDGET) -> None:
        self.seconds = clamp_budget(seconds)
        self._started = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self._started

    def remaining(self) -> float:
        return max(0.0, self.seconds - self.elapsed())

    def expired(self) -> bool:
        return self.remaining() <= 0.0
