"""Формат промпта v5: номера вместо entity_id, погода, табло транспорта."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
sys.modules.setdefault("ula_mp", types.ModuleType("ula_mp"))
sys.modules["ula_mp"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_mp.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


intents = _load("intents", "intents.py")
mp = _load("model_prompt", "model_prompt.py")
Entity = intents.Entity


class _State:
    def __init__(self, domain, state, name="X", **attrs):
        self.domain, self.state, self.name, self.attributes = domain, state, name, attrs


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.ents = [
            Entity("vacuum.x20", "Xiaomi Robot Vacuum X20 Max", "Гостиная", "vacuum"),
            Entity("light.zal", "Свет в зале", "Гостиная", "light"),
            Entity("weather.home", "Forecast Home", None, "weather"),
            Entity("script.kamin", "Камин", None, "script"),
            Entity("light.blank", "   ", None, "light"),
        ]

    def test_handles_and_resolve(self):
        system, handles = mp.build(self.ents, {"зал": "Гостиная"})
        self.assertIn("Инструменты:", system)
        self.assertIn("Гостиная (зал)", system)
        self.assertNotIn("light.zal", system)  # модель видит только номера
        rev = {v: k for k, v in handles.items()}
        args = mp.resolve({"entity_id": rev["vacuum.x20"], "service": "start"}, handles)
        self.assertEqual(args["entity_id"], "vacuum.x20")
        many = mp.resolve({"entity_ids": [rev["light.zal"], rev["vacuum.x20"]]}, handles)
        self.assertEqual(many["entity_ids"], ["light.zal", "vacuum.x20"])
        script = mp.resolve({"script_id": rev["script.kamin"] + "."}, handles)
        self.assertEqual(script["script_id"], "script.kamin")

    def test_unknown_handle_is_not_invented(self):
        _, handles = mp.build(self.ents)
        self.assertEqual(mp.resolve({"entity_id": "99"}, handles)["entity_id"], "99")

    def test_blank_name_falls_back_to_id(self):
        system, _ = mp.build(self.ents)
        self.assertIn("light blank", system)
        self.assertNotRegex(system, r"\n\d+ light\s*\n")


class SpeechTest(unittest.TestCase):
    def test_weather(self):
        text = intents.state_speech(_State("weather", "rainy", temperature=7.5, temperature_unit="°C"))
        self.assertEqual(text, "Погода: дождь, 7,5 °C")

    def test_departure_in_minutes(self):
        soon = (datetime.now(timezone.utc) + timedelta(minutes=7, seconds=20)).isoformat()
        text = intents.state_speech(_State("sensor", soon, "Libenska A", device_class="timestamp"))
        self.assertRegex(text, r"^Libenska A: через 7 мин \(\d\d:\d\d\)$")

    def test_transport_sensor_filter(self):
        self.assertTrue(intents.is_transport_sensor("sensor.libenska_a_next_departure_time_1"))
        self.assertFalse(intents.is_transport_sensor("sensor.libenska_a_next_route_name_1"))
        self.assertTrue(intents.usable_for_voice(entity_id="sensor.libenska_a_next_departure_time_1",
                                                 domain="sensor", device_class="timestamp"))
        self.assertTrue(intents.usable_for_voice(entity_id="binary_sensor.door", domain="binary_sensor",
                                                 device_class="door"))
        self.assertFalse(intents.usable_for_voice(entity_id="binary_sensor.update", domain="binary_sensor",
                                                  device_class="update"))

    def test_pink_color(self):
        self.assertIn("pink", intents.COLORS)


if __name__ == "__main__":
    unittest.main()
