"""Обучение вероятностного выбора устройства для первого шага.

Корпус: фраза -> вызов (имя функции + entity_id). Модель — логистическая регрессия по
символьным n-граммам: переживает опечатки и падежи, и даёт калиброванную уверенность,
по которой можно отказаться от ответа вместо угадывания.

Веса выгружаются в `data/selector.json`: в рантайме только сложение разреженных весов,
никаких зависимостей. Скрипт сам сверяет рантайм с sklearn и печатает пороги
уверенности, посчитанные на отложенной части корпуса.

Запуск: python3 tools/train_selector.py --corpus train_ru_gen.jsonl \
        --entities entities.json --out custom_components/universal_llm_assist/data/selector.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import types
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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


_load("intents", "intents.py")
selector_module = _load("selector", "selector.py")
grams = selector_module.grams

GRAM_RANGE = selector_module.GRAM_RANGE
WEIGHT_CUTOFF = 1e-4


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
                (
                    m["content"]
                    for m in messages
                    if m["role"] == "assistant" and "<start_function_call>" in str(m.get("content"))
                ),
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
    parser.add_argument("--c", type=float, default=8.0)
    args = parser.parse_args()

    known = {item["entity_id"] for item in json.load(open(args.entities, encoding="utf-8"))}
    rows = [(phrase, target) for phrase, target in load_corpus(args.corpus) if target in known]
    random.Random(args.seed).shuffle(rows)
    cut = int(len(rows) * args.holdout)
    holdout, train = rows[:cut], rows[cut:]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=GRAM_RANGE,
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
    )
    matrix = vectorizer.fit_transform([phrase for phrase, _ in train])
    model = LogisticRegression(max_iter=2000, C=args.c, n_jobs=-1)
    model.fit(matrix, [target for _, target in train])

    # Наши n-граммы обязаны совпадать с теми, на которых учили.
    analyzer = vectorizer.build_analyzer()
    mismatch = sum(1 for phrase, _ in train[:200] if sorted(analyzer(phrase)) != sorted(grams(phrase)))
    if mismatch:
        print(f"ВНИМАНИЕ: n-граммы расходятся на {mismatch} из 200 фраз")

    features = vectorizer.get_feature_names_out()
    table: dict[str, list[list[float]]] = {}
    for position, name in enumerate(features):
        column = model.coef_[:, position]
        row = [
            [int(index), round(float(weight), 5)]
            for index, weight in enumerate(column)
            if abs(float(weight)) >= WEIGHT_CUTOFF
        ]
        if row:
            table[str(name)] = row
    payload = {
        "version": 3,
        "kind": "logistic",
        "labels": [str(label) for label in model.classes_],
        "intercept": [round(float(value), 5) for value in model.intercept_],
        "grams": table,
        "idf": {str(features[index]): round(float(vectorizer.idf_[index]), 5) for index in range(len(features))},
        "p_min": 0.80,
        "margin": 0.10,
    }
    entity_module = sys.modules["ula_sel.intents"]
    payload["house"] = selector_module.house_hash(
        [entity_module.Entity(**item) for item in json.load(open(args.entities, encoding="utf-8"))]
    )
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size = Path(args.out).stat().st_size / 1024
    print(
        f"фраз: {len(rows)}, меток: {len(payload['labels'])}, n-грамм: {len(features)} "
        f"(с весами {len(table)}), файл {size:.0f} КБ, holdout {len(holdout)}"
    )

    # --- выгрузка обязана считать то же, что sklearn -------------------
    runtime = selector_module.Selector(args.out)
    worst = 0.0
    for phrase, _ in holdout[:200]:
        expected = model.predict_proba(vectorizer.transform([phrase]))[0]
        mine = runtime.probabilities(phrase)
        for index, label in enumerate(model.classes_):
            worst = max(worst, abs(mine.get(str(label), 0.0) - float(expected[index])))
    print(f"расхождение с sklearn: {worst:.2e}")

    # --- пороги уверенности на отложенной части ------------------------
    labels_known = set(payload["labels"])
    for p_min in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for margin in (0.05, 0.10, 0.20):
            good = wrong = 0
            for phrase, target in holdout:
                if target not in labels_known:
                    continue
                order = runtime.rank(phrase)
                if not order or order[0][0] < p_min:
                    continue
                if len(order) > 1 and order[0][0] - order[1][0] < margin:
                    continue
                if order[0][1] == target:
                    good += 1
                else:
                    wrong += 1
            decided = good + wrong
            if not decided:
                continue
            precision = good / decided * 100
            if precision >= 99.0:
                print(
                    f"  p_min {p_min:.2f}, margin {margin:.2f}: решает {decided / len(holdout) * 100:5.1f}%, "
                    f"точность {precision:5.2f}%, ошибок {wrong}"
                )


if __name__ == "__main__":
    main()
