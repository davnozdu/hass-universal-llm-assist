"""Журнал разговоров для будущего обучения: что сказали, что сделали, верно ли.

Только стандартная библиотека. Пишется построчно (JSON Lines) сегментами по несколько
мегабайт; когда всё вместе превышает лимит (по умолчанию 500 МБ), самые старые сегменты
удаляются целиком. Ошибки записи журнал глотает: разговор важнее.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

HISTORY_MAX_BYTES = 500 * 1024 * 1024
SEGMENT_BYTES = 8 * 1024 * 1024
PREFIX = "history-"
SUFFIX = ".jsonl"


class HistoryLog:
    def __init__(
        self,
        directory: Path | str,
        max_bytes: int = HISTORY_MAX_BYTES,
        segment_bytes: int = SEGMENT_BYTES,
    ) -> None:
        self.directory = Path(directory)
        self.max_bytes = max(int(max_bytes), 1)
        # Сегмент не больше десятой доли лимита, иначе чистка выбрасывала бы слишком много за раз.
        self.segment_bytes = max(1, min(int(segment_bytes), self.max_bytes // 10 or 1))

    # --- файлы -----------------------------------------------------------
    def segments(self) -> list[Path]:
        try:
            found = [p for p in self.directory.iterdir() if p.name.startswith(PREFIX) and p.name.endswith(SUFFIX)]
        except OSError:
            return []
        return sorted(found, key=lambda p: p.name)

    def size(self) -> int:
        total = 0
        for path in self.segments():
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def _current(self) -> Path:
        files = self.segments()
        if files:
            try:
                if files[-1].stat().st_size < self.segment_bytes:
                    return files[-1]
            except OSError:
                pass
            number = int(files[-1].name[len(PREFIX) : -len(SUFFIX)] or 0) + 1
        else:
            number = 1
        return self.directory / f"{PREFIX}{number:08d}{SUFFIX}"

    def trim(self) -> int:
        """Удалить самые старые сегменты, пока всё вместе больше лимита. Новейший не трогаем."""
        removed = 0
        files = self.segments()
        total = self.size()
        while total > self.max_bytes and len(files) > 1:
            oldest = files.pop(0)
            try:
                total -= oldest.stat().st_size
                oldest.unlink()
                removed += 1
            except OSError:
                break
        return removed

    # --- запись и чтение ---------------------------------------------------
    def append(self, record: dict[str, Any]) -> bool:
        """Дописать запись. Возвращает False, если записать не удалось."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self._current()
            fresh = not path.exists()
            line = json.dumps({"ts": round(time.time(), 1), **record}, ensure_ascii=False, default=str)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            if fresh:
                self.trim()
            return True
        except (OSError, TypeError, ValueError) as err:
            LOGGER.debug("журнал не записан: %s", err)
            return False

    def read(self, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """Записи от старых к новым; битые строки пропускаются."""
        count = 0
        for path in self.segments():
            try:
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            item = json.loads(line)
                        except ValueError:
                            continue
                        yield item
                        count += 1
                        if limit is not None and count >= limit:
                            return
            except OSError:
                continue
