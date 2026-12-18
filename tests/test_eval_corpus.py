"""Корпус бытовых фраз (tests/corpus) через первый и второй этап.

Порог — то, что уже достигнуто: ни одного неверного действия и не меньше 99%
верных ответов. Новое правило, которое ломает чужие фразы, заметно сразу.
Полный прогон: python -m tools.eval.run --stage 1 (или 2) --failures out.jsonl
"""

from __future__ import annotations

import asyncio

import pytest

from tools.eval.houses import HOUSES
from tools.eval.run import evaluate


@pytest.mark.parametrize("stage, minimum", [(1, 0.99), (2, 0.995)])
def test_corpus(stage: int, minimum: float):
    stats, failures = asyncio.run(evaluate(stage, list(HOUSES)))
    total = stats["ALL"]
    bad = [f"{row['house']}: {row['text']} -> {row['got_calls']}" for row in failures
           if row["got_outcome"] in ("WRONG", "CRASH", "DEAD")]
    assert not bad, "\n".join(bad[:20])
    for key in HOUSES:
        core = stats[f"{key}:core"]
        assert core["OK"] / core["n"] >= 0.99, key
    assert total["OK"] / total["n"] >= minimum
    assert stats["recall"]["hit"] == stats["recall"]["n"]
