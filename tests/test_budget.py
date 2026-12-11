"""Бюджет ответа: разбор значения и дедлайн."""

import importlib.util
import sys
import time
from pathlib import Path
import types
import unittest

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"

sys.modules.setdefault("ula_budget", types.ModuleType("ula_budget"))
sys.modules["ula_budget"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_budget.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


budget = _load("budget", "budget.py")


class ClampTest(unittest.TestCase):
    def test_default_when_missing(self):
        self.assertEqual(budget.clamp_budget(None), budget.DEFAULT_BUDGET)
        self.assertEqual(budget.clamp_budget("abc"), budget.DEFAULT_BUDGET)

    def test_reasonable_value_kept(self):
        self.assertEqual(budget.clamp_budget(6), 6.0)
        self.assertEqual(budget.clamp_budget("12"), 12.0)

    def test_too_small_becomes_minimum(self):
        """Ноль секунд означал бы «никогда не ждём» — это не бюджет, а отказ."""
        self.assertEqual(budget.clamp_budget(0), budget.MIN_BUDGET)
        self.assertEqual(budget.clamp_budget(-5), budget.MIN_BUDGET)

    def test_too_big_is_capped(self):
        self.assertEqual(budget.clamp_budget(600), budget.MAX_BUDGET)

    def test_nan_falls_back_to_default(self):
        self.assertEqual(budget.clamp_budget(float("nan")), budget.DEFAULT_BUDGET)

    def test_slow_machine_can_raise_it(self):
        """На Celeron 20 секунд — рабочее значение, и оно должно проходить как есть."""
        self.assertEqual(budget.clamp_budget(20), 20.0)


class DefaultTest(unittest.TestCase):
    def test_default_is_three_seconds(self):
        """Тёплый разбор на NAS — 1.3–2.0 с, поэтому бюджет по умолчанию 3 с."""
        self.assertEqual(budget.DEFAULT_BUDGET, 3.0)
        self.assertLess(budget.DEFAULT_BUDGET, budget.MAX_BUDGET)


class DeadlineTest(unittest.TestCase):
    def test_fresh_deadline_has_time(self):
        deadline = budget.Deadline(5)
        self.assertFalse(deadline.expired())
        self.assertGreater(deadline.remaining(), 4.5)

    def test_expired_after_the_budget(self):
        # Ниже MIN_BUDGET значение не опускается — берём самый короткий допустимый.
        deadline = budget.Deadline(budget.MIN_BUDGET)
        time.sleep(budget.MIN_BUDGET + 0.05)
        self.assertTrue(deadline.expired())
        self.assertEqual(deadline.remaining(), 0.0)

    def test_elapsed_grows(self):
        deadline = budget.Deadline(5)
        time.sleep(0.1)
        self.assertGreaterEqual(deadline.elapsed(), 0.1)

    def test_deadline_from_bad_value_uses_default(self):
        self.assertEqual(budget.Deadline("нет числа").seconds, budget.DEFAULT_BUDGET)


if __name__ == "__main__":
    unittest.main()
