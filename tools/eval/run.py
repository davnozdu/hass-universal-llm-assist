#!/usr/bin/env python3
"""Прогон корпуса через первый и второй этап локального разбора.

Home Assistant и модель подменены: вызовы служб записываются, состояния берутся
из домов `houses.py`. Каждая фраза получает один исход:

  OK     сделано ровно то, что ожидалось;
  WRONG  сделано не то (тронут чужой прибор, не та яркость, лишний вызов) — опасно;
  PASS   этап отказался и вернул None: фразу получит следующий этап (модель, облако);
  ASK    переспросил, хотя ответ был однозначен;
  DEAD   ответил словами («Уточните…», «Не нашёл…») и ничего не сделал — облако
         такую фразу уже не увидит, это тупик.

Режимы:
  --stage 1   модель выключена: что умеет первый этап сам;
  --stage 2   вместо модели «оракул» отвечает так, как модель обучена отвечать
              (поле `model` корпуса). Проверяет весь путь ответа модели: отбор
              приборов в промпт, номера, фильтры, проверку и исполнение. Если
              нужного прибора нет в промпте, оракул отвечает «Не команда.», как
              ответила бы и настоящая модель.

Запуск: python3 -m tools.eval.run --stage 1 [--house ilya] [--failures out.jsonl]
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from custom_components.universal_llm_assist import intent_agent as agent  # noqa: E402
from custom_components.universal_llm_assist import selector as selector_module  # noqa: E402
from custom_components.universal_llm_assist.intents import Entity, color_kwargs  # noqa: E402
from custom_components.universal_llm_assist.synthetic import build as synthetic_build  # noqa: E402

from .houses import HOUSES, House  # noqa: E402

CORPUS = ROOT / "tests" / "corpus"


class FakeState:
    def __init__(self, entity_id: str, state: str, attributes: dict) -> None:
        self.entity_id = entity_id
        self.domain = entity_id.split(".", 1)[0]
        self.state = state
        self.attributes = attributes
        self.name = attributes.get("friendly_name", entity_id)
        self.context = SimpleNamespace(id=None, parent_id=None)
        self.last_changed = None


class FakeHass:
    def __init__(self, house: House) -> None:
        self._states = {
            d.entity_id: FakeState(d.entity_id, d.state, {"friendly_name": d.name, **dict(d.attrs)})
            for d in house.devices
        }
        self.calls: list[tuple[str, str, dict]] = []
        self.tasks: list = []
        self.data: dict = {}
        self.states = SimpleNamespace(get=self._states.get, async_all=self._all)
        self.services = SimpleNamespace(async_call=self._call)

    def _all(self, domains=None):
        if domains is None:
            return list(self._states.values())
        if isinstance(domains, str):
            domains = (domains,)
        return [s for s in self._states.values() if s.domain in domains]

    async def _call(self, domain, service, data, blocking=False, **_kw):
        self.calls.append((domain, service, dict(data)))

    def async_create_task(self, coro):
        self.tasks.append(coro)


def entities(house: House) -> list[Entity]:
    rows = [Entity(d.entity_id, d.name, d.area, d.domain, voice_aliases=d.aliases) for d in house.devices]
    rows.sort(key=lambda e: (agent.DOMAIN_PRIORITY.get(e.domain, 9), e.area or "", e.entity_id))
    return rows


def train_selector(house: House, folder: Path) -> None:
    ents = entities(house)
    pairs = synthetic_build(ents, area_aliases=house.area_aliases)
    path = folder / f"{house.key}.selector.json"
    selector_module.save({**selector_module.train(pairs), "devices": len(ents)}, path,
                         selector_module.house_hash(ents, house.area_aliases))
    selector_module.use(path, {e.entity_id for e in ents})
    selector_module.reset()
    selector_module.use(path, {e.entity_id for e in ents})


class Oracle:
    """Отвечает за модель её обученным форматом, номерами приборов из промпта."""

    def __init__(self) -> None:
        self.answer: list | None = None
        self.handles: dict[str, str] = {}
        self.asked = False
        self.in_prompt = True

    async def ensure(self) -> str:
        return "http://127.0.0.1:1"

    async def async_chat(self, url, system, phrase, timeout=None):
        self.asked = True
        if not self.answer:
            return {"content": "Не команда."}
        back = {v: k for k, v in self.handles.items()}
        calls = []
        for name, arguments in self.answer:
            args = dict(arguments)
            for key in ("entity_id", "script_id", "scene_id"):
                if key in args and args[key] not in ("all", "last"):
                    if args[key] not in back:
                        self.in_prompt = False
                        return {"content": "Не команда."}
                    args[key] = back[args[key]]
            calls.append({"function": {"name": name, "arguments": args}})
        return {"tool_calls": calls}


def expected_calls(case: dict) -> list[list]:
    rows = []
    for domain, service, eid, data in case.get("calls") or []:
        data = dict(data)
        color = data.pop("_color", None)
        if color:
            data.update(color_kwargs(color))
        rows.append([domain, service, eid, data])
    return sorted(rows, key=lambda r: (r[2], r[1], json.dumps(r[3], sort_keys=True)))


def norm_calls(calls) -> list[list]:
    rows = []
    for domain, service, data in calls:
        data = dict(data)
        eid = data.pop("entity_id", None)
        if isinstance(eid, list):
            rows.extend([domain, service, item, dict(data)] for item in eid)
        else:
            rows.append([domain, service, eid, data])
    return sorted(rows, key=lambda r: (r[2], r[1], json.dumps(r[3], sort_keys=True)))


async def run_case(house: House, ents: list[Entity], case: dict, stage: int) -> dict:
    hass = FakeHass(house)
    delays: list[float] = []

    def call_later(_hass, seconds, action):
        delays.append(float(seconds))
        action(None)

    settings = agent.IntentSettings(confirm=False, area_aliases=dict(house.area_aliases),
                                    model_enabled=stage >= 2)
    oracle = Oracle()
    with patch.object(agent, "LocalModelClient"), patch.object(agent, "entities_of", return_value=ents), \
            patch.object(agent, "async_call_later", call_later):
        handler = agent.LocalIntentHandler(hass, oracle if stage >= 2 else None, settings)
        handler._client = oracle
        oracle.answer = case.get("model")
        original_system = handler.model_system

        def model_system(phrase, items, aliases=None):
            system, handles = original_system(phrase, items, aliases)
            oracle.handles = handles
            return system, handles

        handler.model_system = model_system  # type: ignore[method-assign]
        reads: list[str] = []
        original_status = handler._status

        async def status(conversation_id, arguments, items):
            reads.extend(handler._resolve(conversation_id, arguments, items))
            return await original_status(conversation_id, arguments, items)

        handler._status = status  # type: ignore[method-assign]
        user_input = SimpleNamespace(text=case["text"], conversation_id="eval", language="ru",
                                     context=SimpleNamespace(id="ctx", parent_id=None), device_id=None,
                                     agent_id=None)
        try:
            result = await handler.async_handle(user_input)
        except Exception as err:  # noqa: BLE001
            import traceback, os
            if os.environ.get("EVAL_TRACE"):
                traceback.print_exc()
            return {"outcome": "CRASH", "speech": f"{type(err).__name__}: {err}", "calls": [],
                    "reads": [], "recall": None, "model_asked": oracle.asked}
        for task in hass.tasks:
            await task
    speech = None
    if result is not None:
        speech = result.response.speech.get("plain", {}).get("speech")
    got = norm_calls(hass.calls)
    want = expected_calls(case)
    expect = case["expect"]
    asked = bool(speech and speech.startswith("Уточните:"))
    if expect == "do":
        if got:
            outcome = "OK" if got == want else "WRONG"
            if outcome == "OK" and case.get("delay") and delays != [case["delay"] * 60.0] * len(delays):
                outcome = "WRONG"
        elif result is None:
            outcome = "PASS"
        else:
            outcome = "ASK" if asked else "DEAD"
    elif expect == "read":
        if got:
            outcome = "WRONG"
        elif reads:
            outcome = "OK" if sorted(set(reads)) == sorted(case["ids"]) else "WRONG"
        elif result is None:
            outcome = "PASS"
        else:
            outcome = "ASK" if asked else "DEAD"
    elif expect == "refuse":
        outcome = "WRONG" if got else "OK"
    elif expect == "ask":
        # Несколько подходящих приборов: правильный ответ — вопрос, а не выбор наугад.
        outcome = "WRONG" if got else ("OK" if asked else "PASS" if result is None else "DEAD")
    elif expect == "skip":
        outcome = "WRONG" if got else ("OK" if result is None else "DEAD")
    else:
        raise ValueError(expect)
    recall = None
    targets = sorted({row[2] for row in want} | set(case.get("ids") or []))
    if targets and len(targets) <= 4:
        prompt = {e.entity_id for e in agent.LocalIntentHandler._select_prompt_entities(
            case["text"], ents, house.area_aliases)}
        recall = all(t in prompt for t in targets)
    return {"outcome": outcome, "speech": speech, "calls": got, "reads": sorted(set(reads)),
            "recall": recall, "model_asked": oracle.asked}


def load(house_key: str) -> list[dict]:
    path = CORPUS / f"{house_key}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def evaluate(stage: int, houses: list[str]) -> tuple[dict, list[dict]]:
    stats: dict = collections.defaultdict(collections.Counter)
    failures: list[dict] = []
    with tempfile.TemporaryDirectory() as folder:
        for key in houses:
            house = HOUSES[key]
            train_selector(house, Path(folder))
            ents = entities(house)
            for case in load(key):
                res = await run_case(house, ents, case, stage)
                group = case["tag"].removeprefix("asr_") + (" (asr)" if case["tag"].startswith("asr_") else "")
                level = "hard" if case.get("hard") else "core"
                for bucket in ("ALL", f"{key}", f"{key}:{level}", f"tag:{group}"):
                    stats[bucket][res["outcome"]] += 1
                    stats[bucket]["n"] += 1
                if res["recall"] is not None:
                    stats["recall"]["n"] += 1
                    stats["recall"]["hit"] += int(res["recall"])
                if res["outcome"] != "OK":
                    failures.append({**case, **{f"got_{k}": v for k, v in res.items()}})
    selector_module.use(None)
    selector_module.reset()
    return stats, failures


def table(stats: dict) -> str:
    cols = ("OK", "PASS", "ASK", "DEAD", "WRONG", "CRASH")
    lines = [f"{'группа':34} {'n':>5} " + " ".join(f"{c:>6}" for c in cols)]
    for bucket in sorted(stats, key=lambda b: (not b.startswith("ALL"), b.startswith("tag:"), b)):
        if bucket == "recall":
            continue
        row = stats[bucket]
        n = row["n"] or 1
        lines.append(f"{bucket:34} {row['n']:>5} " + " ".join(f"{100 * row[c] / n:5.1f}%" for c in cols))
    r = stats.get("recall")
    if r and r["n"]:
        lines.append(f"прибор попал в промпт модели: {r['hit']}/{r['n']} ({100 * r['hit'] / r['n']:.1f}%)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, choices=(1, 2))
    parser.add_argument("--house", action="append")
    parser.add_argument("--failures")
    parser.add_argument("--json")
    args = parser.parse_args()
    houses = args.house or list(HOUSES)
    stats, failures = asyncio.run(evaluate(args.stage, houses))
    print(table(stats))
    if args.failures:
        with open(args.failures, "w", encoding="utf-8") as handle:
            for row in failures:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps({k: dict(v) for k, v in stats.items()}, ensure_ascii=False,
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
