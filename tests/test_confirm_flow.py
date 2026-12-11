"""Подтверждение «верно?»: отрицание, откат и счёт до кэша."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
sys.modules.setdefault("ula_confirm", types.ModuleType("ula_confirm"))
sys.modules["ula_confirm"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_confirm.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


agent = _load("confirm", "confirm.py")
learned_module = _load("learned", "learned.py")


class NegationTest(unittest.TestCase):
    def test_plain_negations(self):
        for phrase in (
            "нет", "Нет.", "не то", "не так", "неправильно", "неверно", "отмена", "отмени",
            "стоп", "нет, неправильно", "Нет, не то!",
        ):
            self.assertTrue(agent.is_negation(phrase), phrase)

    def test_single_words_are_not_negations(self):
        for phrase in ("да", "включи свет", "включи нет", "", "нетто"):
            self.assertFalse(agent.is_negation(phrase), phrase)


class AffirmationTest(unittest.TestCase):
    def test_plain_affirmations(self):
        for phrase in ("да", "Да.", "верно", "правильно", "ага", "точно", "да, правильно", "да всё верно"):
            self.assertTrue(agent.is_affirmation(phrase), phrase)

    def test_commands_are_not_affirmations(self):
        for phrase in ("включи свет", "да нет наверное", "", "также включи свет", "давай свет"):
            self.assertFalse(agent.is_affirmation(phrase), phrase)

    def test_commands_are_not_negations(self):
        for phrase in ("нет света в зале", "включи свет", "неправильный ответ модели"):
            self.assertFalse(agent.is_negation(phrase), phrase)


class RollbackTest(unittest.TestCase):
    def test_lights_and_switches_return_to_previous_state(self):
        snapshot = [
            {"entity_id": "light.zal", "state": "off", "brightness": None},
            {"entity_id": "light.kukhnia", "state": "on", "brightness": 128},
            {"entity_id": "switch.boiler", "state": "off"},
        ]
        calls = agent.rollback_calls(snapshot)
        self.assertIn(("light", "turn_off", {"entity_id": "light.zal"}), calls)
        self.assertIn(
            ("light", "turn_on", {"entity_id": "light.kukhnia", "brightness": 128}), calls
        )
        self.assertIn(("switch", "turn_off", {"entity_id": "switch.boiler"}), calls)

    def test_media_and_climate_restore_values(self):
        snapshot = [
            {"entity_id": "media_player.tv", "state": "playing", "volume": 0.35},
            {"entity_id": "climate.kot", "state": "heat", "temperature": 21.5},
        ]
        calls = agent.rollback_calls(snapshot)
        self.assertIn(
            ("media_player", "volume_set", {"entity_id": "media_player.tv", "volume_level": 0.35}),
            calls,
        )
        self.assertIn(("media_player", "media_play", {"entity_id": "media_player.tv"}), calls)
        self.assertIn(
            ("climate", "set_temperature", {"entity_id": "climate.kot", "temperature": 21.5}),
            calls,
        )

    def test_unknown_domains_are_skipped(self):
        self.assertEqual(agent.rollback_calls([{"entity_id": "sensor.x", "state": "5"}]), [])


class ConfirmToCacheTest(unittest.TestCase):
    def test_three_confirmations_put_phrase_in_cache(self):
        rules = learned_module.LearnedRules()
        phrase = "включи свет в зале"
        actions = [("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
        known = ["light.zal"]
        self.assertEqual(rules.confirm(phrase, actions, known), "watching")
        rules.confirm(phrase, actions, known)
        self.assertEqual(rules.confirm(phrase, actions, known), "active")
        self.assertEqual(rules.lookup(phrase, known), actions)

    def test_two_confirmations_are_not_enough(self):
        rules = learned_module.LearnedRules()
        phrase = "выключи ночник на кухне"
        actions = [("set_device_state", {"entity_id": "light.kukhnia", "service": "turn_off"})]
        known = ["light.kukhnia"]
        rules.confirm(phrase, actions, known)
        rules.confirm(phrase, actions, known)
        self.assertIsNone(rules.lookup(phrase, known))


if __name__ == "__main__":
    unittest.main()
