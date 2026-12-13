"""Цена ошибки и цена вопроса: порог из риска, а не из головы."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
sys.modules.setdefault("ula_decision", types.ModuleType("ula_decision"))
sys.modules["ula_decision"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_decision.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


decision = _load("decision", "decision.py")


class ThresholdTest(unittest.TestCase):
    def test_threshold_follows_cost_ratio(self):
        self.assertAlmostEqual(decision.threshold(0.35, 1.0), 0.65)
        self.assertAlmostEqual(decision.threshold(0.5, 1.0), 0.5)
        self.assertAlmostEqual(decision.threshold(0.0, 1.0), 1.0)

    def test_question_cost_can_exceed_risk(self):
        self.assertEqual(decision.decide([0.4, 0.3], ask_cost=1.0, wrong_cost=1.0), 0)
        self.assertIsNone(decision.decide([0.4, 0.3], ask_cost=0.0, wrong_cost=1.0))

    def test_dear_mistake_means_act_earlier(self):
        # Вопрос дешёвый (0.1 от ошибки) → порог 0.9: уверенно только 0.95.
        self.assertEqual(decision.decide([0.95, 0.05], ask_cost=0.1, wrong_cost=1.0), 0)
        self.assertIsNone(decision.decide([0.6, 0.4], ask_cost=0.1, wrong_cost=1.0))


class DecideTest(unittest.TestCase):
    def test_confident_leader_wins(self):
        self.assertEqual(decision.decide([0.9, 0.05, 0.05]), 0)

    def test_coin_flip_asks(self):
        self.assertIsNone(decision.decide([0.5, 0.45, 0.05]))

    def test_empty_and_zero_scores(self):
        self.assertIsNone(decision.decide([]))
        self.assertIsNone(decision.decide([0.0, 0.0]))

    def test_unnormalised_scores_are_fine(self):
        self.assertEqual(decision.decide([90.0, 5.0, 5.0]), 0)

    def test_risk_of_acting(self):
        self.assertAlmostEqual(decision.risk_of_acting([0.9, 0.1], 0), 0.1)
        self.assertAlmostEqual(decision.risk_of_acting([0.9, 0.1], 1), 0.9)


if __name__ == "__main__":
    unittest.main()
