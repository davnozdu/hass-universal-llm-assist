"""Отбор того, что видит модель: служебное и дубли не попадают, выученное остаётся."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"

# Модули используют относительные импорты: грузим их внутри одноразового пакета.
sys.modules.setdefault("ula_filter", types.ModuleType("ula_filter"))
sys.modules["ula_filter"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_filter.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


intents = _load("intents", "intents.py")
learned = _load("learned", "learned.py")


class VoiceFilterTests(unittest.TestCase):
    def test_light_is_visible(self):
        self.assertTrue(
            intents.usable_for_voice(
                entity_id="light.zal", domain="light", category=None, device_class=None
            )
        )

    def test_config_switch_is_hidden(self):
        # «Сброс фильтра», «блокировка от детей» — настройки прибора, не команда голосом.
        self.assertFalse(
            intents.usable_for_voice(
                entity_id="switch.fountain_35l_reset_filter",
                domain="switch",
                category="config",
                device_class=None,
            )
        )

    def test_diagnostic_entity_is_hidden(self):
        self.assertFalse(
            intents.usable_for_voice(
                entity_id="sensor.xiaomi_rssi",
                domain="sensor",
                category="diagnostic",
                device_class="signal_strength",
            )
        )

    def test_owntone_output_is_hidden(self):
        # Вывод музыкального сервера дублирует настоящий телевизор или колонку.
        self.assertFalse(
            intents.usable_for_voice(
                entity_id="media_player.owntone_output_televizor",
                domain="media_player",
                category=None,
                device_class=None,
            )
        )

    def test_real_player_is_visible(self):
        self.assertTrue(
            intents.usable_for_voice(
                entity_id="media_player.televizor",
                domain="media_player",
                category=None,
                device_class=None,
            )
        )

    def test_useful_sensors_are_visible(self):
        for kind in ("temperature", "humidity", "carbon_dioxide"):
            with self.subTest(kind=kind):
                self.assertTrue(
                    intents.usable_for_voice(
                        entity_id=f"sensor.zal_{kind}", domain="sensor", device_class=kind
                    )
                )

    def test_other_sensors_are_hidden(self):
        for kind in (None, "timestamp", "pm25", "illuminance"):
            with self.subTest(kind=kind):
                self.assertFalse(
                    intents.usable_for_voice(
                        entity_id="sensor.zal_x", domain="sensor", device_class=kind
                    )
                )


def _rules():
    return learned.LearnedRules(
        {
            "включи свет в зале": {
                "phrase": "включи свет в зале",
                "actions": [["set_device_state", {"entity_id": "light.zal", "service": "turn_on"}]],
                "signature": "x",
                "count": 3,
                "status": "active",
            },
            "выключи всё": {
                "phrase": "выключи всё",
                "actions": [["set_device_state", {"entity_id": "all", "service": "turn_off"}]],
                "signature": "y",
                "count": 1,
                "status": "watching",
            },
            "свет в туалете и ванной": {
                "phrase": "свет в туалете и ванной",
                "actions": [
                    [
                        "set_device_state",
                        {"entity_ids": ["light.tualet", "light.vanna"], "service": "turn_on"},
                    ]
                ],
                "signature": "z",
                "count": 2,
                "status": "active",
            },
            "найди фильм": {
                "phrase": "найди фильм",
                "actions": [
                    ["play_media", {"entity_id": "media_player.televizor", "query": "x"}]
                ],
                "signature": "w",
                "count": 1,
                "status": "active",
            },
        }
    )


class LearnedEntityIdsTests(unittest.TestCase):
    def test_collects_entities_from_rules(self):
        found = _rules().entity_ids()
        self.assertEqual(
            found, {"light.zal", "light.tualet", "light.vanna", "media_player.televizor"}
        )

    def test_ignores_all_and_last(self):
        found = _rules().entity_ids()
        self.assertNotIn("all", found)
        self.assertNotIn("last", found)

    def test_empty_store(self):
        self.assertEqual(learned.LearnedRules().entity_ids(), set())


if __name__ == "__main__":
    unittest.main()
