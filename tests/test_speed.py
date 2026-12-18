"""Скорость ответа: сколько ждём приборы и сколько думает первый этап.

«Выключи весь свет в доме» раньше ждал каждый светильник по очереди: при
ответе прибора за 0,2 с дом на 12 светильников молчал 2,4 с. Теперь один вызов
службы на группу приборов, Home Assistant опрашивает их одновременно.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from tools.eval import run as harness
from tools.eval.houses import HOUSES

DELAY = 0.2


def _run(monkeypatch, house_key: str, text: str):
    blocking_calls: list[tuple[str, str, dict]] = []
    original = harness.FakeHass._call

    async def slow(self, domain, service, data, blocking=False, **kw):
        if blocking:
            blocking_calls.append((domain, service, dict(data)))
            await asyncio.sleep(DELAY)
        return await original(self, domain, service, data, blocking, **kw)

    monkeypatch.setattr(harness.FakeHass, "_call", slow)
    house = HOUSES[house_key]
    case = {"text": text, "expect": "do", "tag": "speed"}
    started = time.perf_counter()
    result = asyncio.run(harness.run_case(house, harness.entities(house), case, 1))
    return result, blocking_calls, time.perf_counter() - started


@pytest.mark.parametrize("house_key", list(HOUSES))
def test_whole_house_light_is_one_call(monkeypatch, house_key):
    result, calls, seconds = _run(monkeypatch, house_key, "выключи весь свет в доме")
    assert len(result["calls"]) >= 10, result
    assert len(calls) == 1, calls
    domain, service, data = calls[0]
    assert (domain, service) == ("light", "turn_off")
    assert sorted(data["entity_id"]) == sorted(row[2] for row in result["calls"])
    assert seconds < DELAY * 3


def test_single_device_keeps_plain_entity_id(monkeypatch):
    result, calls, _ = _run(monkeypatch, "ilya", "включи свет на кухне")
    assert len(calls) == 1
    assert isinstance(calls[0][2]["entity_id"], str)


def test_room_typo_fix_is_cheap(monkeypatch):
    """Поправка «в зали» обходит все приборы дома только для слова, похожего на
    комнату; обычные фразы её не задевают (раньше обход шёл на каждой фразе с
    «в/на» и съедал три четверти времени первого этапа)."""
    from custom_components.universal_llm_assist import fast_path

    seen = []
    original = fast_path.aliases
    monkeypatch.setattr(fast_path, "aliases", lambda entity: seen.append(entity) or original(entity))
    house = HOUSES["big"]
    ents = harness.entities(house)
    for phrase in ("включи свет в гостиной", "выключи лампу на столе", "включи телевизор в спальне"):
        assert fast_path.fix_room_typos(phrase, ents, house.area_aliases) == phrase
    assert seen == []
    assert fast_path.fix_room_typos("свет в каридоре", ents, house.area_aliases) == "свет в коридор"
