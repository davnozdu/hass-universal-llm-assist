"""First pipeline stage must stay silent (return None) whenever it is in doubt."""

import importlib
import sys
import types
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
package = types.ModuleType("ula_under_test")
package.__path__ = [str(PKG)]
sys.modules["ula_under_test"] = package
fast_path = importlib.import_module("ula_under_test.fast_path")
learned = importlib.import_module("ula_under_test.learned")
Entity = importlib.import_module("ula_under_test.intents").Entity

ENTITIES = [
    Entity("light.svet_zal", "Свет в зале", "", "light"),
    Entity("light.svet_spalnia", "Свет спальня", "Спальня", "light"),
    Entity("sensor.spalnia_temperature", "Спальня Температура", "Спальня", "sensor"),
]


class GuardTests(unittest.TestCase):
    def test_silent_when_in_doubt(self):
        for phrase in (
            "не включай свет в зале",
            "не выключай свет в зале",
            "почему не включается свет в зале",
            "выключи свет в зале на ночь",
            "включи свет в зале на пять минут",
            "включи свет в зале завтра в семь утра",
            "включи свет в зале в 7 часов",
            "выключи свет в зале и поставь будильник",
            "выключи весь свет кроме кухни",
            "погоди выключи свет в зале",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(fast_path.match(phrase, ENTITIES))

    def test_plain_commands_still_work(self):
        actions = fast_path.match("включи свет в зале", ENTITIES)
        self.assertEqual(actions[0].arguments, {"entity_id": "light.svet_zal", "service": "turn_on"})
        actions = fast_path.match("выключи свет в зале через пять минут", ENTITIES)
        self.assertEqual(actions[0].arguments["delay_min"], 5)
        self.assertIsNotNone(fast_path.match("выключи весь свет в доме", ENTITIES))
        # «Весь свет в спальне» — обычная команда (так её приводит и справка Алисы):
        # это все светильники одной комнаты, а не повод молчать.
        actions = fast_path.match("выключи весь свет в спальне", ENTITIES)
        self.assertEqual(actions[0].arguments, {"entity_id": "light.svet_spalnia", "service": "turn_off"})

    def test_compound_numbers(self):
        self.assertEqual(fast_path.number_from("двадцать пять процентов"), 25)
        self.assertEqual(fast_path.number_from("пятьдесят"), 50)
        self.assertEqual(fast_path.number_from("яркость 30"), 30)

    def test_learning_rejects_wrong_sensor_and_risky_phrases(self):
        wrong = [("get_device_status", {"entity_id": "sensor.vanna_osveshchennost"})]
        self.assertFalse(learned.looks_plausible("покажи температуру датчика в ванной", wrong, []))
        ok = [("get_device_status", {"entity_id": "sensor.spalnia_temperature"})]
        self.assertTrue(learned.looks_plausible("какая температура в спальне", ok, []))
        on = [("set_device_state", {"entity_id": "light.svet_zal", "service": "turn_on"})]
        self.assertFalse(learned.looks_plausible("не включай свет в зале", on, []))


if __name__ == "__main__":
    unittest.main()
