"""Обучение вероятностного выбора устройства для первого шага.

Корпус: фраза -> вызов (имя функции + entity_id). Модель — наивный байес по корням
слов: log P(устройство | слова) = log P(устройство) + sum log P(слово | устройство).
Веса выгружаются плоским JSON: в рантайме чистая арифметика, без зависимостей.

Запуск: python3 tools/train_selector.py --corpus train_ru_gen.jsonl \
        --entities entities.json --out custom_components/universal_llm_assist/data/selector.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
sys.modules.setdefault("ula_sel", types.ModuleType("ula_sel"))
sys.modules["ula_sel"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_sel.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


_intents = _load("intents", "intents.py")
_selector = _load("selector", "selector.py")
features = _selector.features

def parse_call(content: str) -> tuple[str, dict] | None:
    body = re.sub(r"<[^>]+>", "", str(content or "")).strip()
    match = re.match(r"call:(\w+)(\{.*\})", body)
    if not match:
        return None
    try:
        return match.group(1), json.loads(match.group(2))
    except json.JSONDecodeError:
        return None


def load_corpus(path: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            messages = record["messages"]
            phrase = next((m["content"] for m in messages if m["role"] == "user"), None)
            call = next(
                (m["content"] for m in messages if m["role"] == "assistant" and "<start_function_call>" in str(m.get("content"))),
                None,
            )
            parsed = parse_call(call) if call else None
            if not phrase or not parsed:
                continue
            _, arguments = parsed
            target = str(arguments.get("entity_id") or "")
            if not target or target in ("all", "last"):
                continue
            rows.append((phrase, target))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--entities", required=True, help="JSON: [{entity_id, name, area, domain}]")
    parser.add_argument("--out", required=True)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    known = {item["entity_id"] for item in json.load(open(args.entities, encoding="utf-8"))}
    rows = [(phrase, target) for phrase, target in load_corpus(args.corpus) if target in known]
    random.Random(args.seed).shuffle(rows)
    cut = int(len(rows) * args.holdout)
    holdout, train = rows[:cut], rows[cut:]

    labels = sorted({target for _, target in train})
    index_of = {label: position for position, label in enumerate(labels)}
    label_counts = Counter(target for _, target in train)
    token_counts: dict[str, Counter] = defaultdict(Counter)
    token_totals: Counter = Counter()

    for phrase, target in train:
        position = index_of[target]
        for token in set(features(phrase)):
            token_counts[token][position] += 1
            token_totals[position] += 1

    vocabulary = len(token_counts)
    total = sum(label_counts.values())
    document_totals = sum(token_totals.values()) or 1
    # Вклад слова — насколько оно поднимает устройство над средним: log P(слово|устройство)
    # минус log P(слово вообще). Слова, которые модель не объясняет, не добавляют ничего,
    # и выбор решает тот прибор, который объясняет больше слов фразы.
    table: dict[str, list[list[float]]] = {}
    for token, counts in token_counts.items():
        common = math.log((sum(counts.values()) + 1) / (document_totals + vocabulary + 1))
        table[token] = [
            [
                position,
                round(
                    math.log((counts[position] + 1) / (token_totals[position] + vocabulary + 1)) - common,
                    4,
                ),
            ]
            for position in counts
        ]
    model = {
        "version": 1,
        "labels": labels,
        "prior": [round(math.log(label_counts[label] / total), 4) for label in labels],
        "tokens": table,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(model, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"фраз: {len(rows)}, меток: {len(labels)}, слов: {vocabulary}, holdout: {len(holdout)}")

    # --- проверка на отложенной части -------------------------------------
    def rank(phrase: str) -> list[tuple[float, str]]:
        scores = list(model["prior"])
        for token in set(features(phrase)):
            row = table.get(token)
            if row is None:
                continue
            for position, weight in row:
                scores[position] += weight
        order = sorted(((score, labels[pos]) for pos, score in enumerate(scores)), reverse=True)
        return order[:3]

    for threshold in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        good = wrong = skipped = 0
        for phrase, target in holdout:
            top = rank(phrase)
            if len(top) < 2 or top[0][0] - top[1][0] < threshold:
                skipped += 1
                continue
            if top[0][1] == target:
                good += 1
            else:
                wrong += 1
        decided = good + wrong
        share = decided / len(holdout) * 100 if holdout else 0
        precision = good / decided * 100 if decided else 0
        print(
            f"  порог {threshold:3.1f}: решает {share:5.1f}% фраз, точность {precision:5.1f}%, "
            f"ошибок {wrong}, молчит {skipped}"
        )


if __name__ == "__main__":
    main()
