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


class CompactAnswerTest(unittest.TestCase):
    """Формат ответа v6: `name(7,turn_on)` — короче JSON на ~40% токенов."""

    CASES = [
        ("set_device_state", {"entity_id": "7", "service": "toggle"}, "set_device_state(7,toggle)"),
        ("set_device_state", {"entity_id": "14", "service": "turn_off", "delay_min": 20},
         "set_device_state(14,turn_off,delay_min=20)"),
        ("set_device_state", {"area": "дом", "domain": "light", "service": "turn_off"},
         "set_device_state(area=дом,domain=light,service=turn_off)"),
        ("set_device_state", {"entity_ids": ["12", "29"], "service": "turn_on"},
         "set_device_state(entity_ids=12|29,service=turn_on)"),
        ("set_brightness", {"entity_id": "2", "step": -20}, "set_brightness(2,step=-20)"),
        ("get_device_status", {"area": "Детская комната", "state": "on"},
         "get_device_status(area=Детская комната,state=on)"),
        ("set_device_value", {"entity_id": "3", "value": 21.5}, "set_device_value(3,21.5)"),
        ("run_script", {"script_id": "23"}, "run_script(23)"),
    ]

    def test_round_trip(self):
        for name, args, short in self.CASES:
            with self.subTest(short=short):
                text = mp.encode_call(name, args)
                self.assertEqual(text, f"<start_function_call>{short}<end_function_call>")
                self.assertEqual(mp.parse_answer(text), [(name, args)])

    def test_ambiguous_value_falls_back_to_json(self):
        # строка "1" коротко прочиталась бы числом — пишем JSON
        text = mp.encode_call("set_device_value", {"entity_id": "3", "value": "1"})
        self.assertIn('call:set_device_value{"entity_id":"3","value":"1"}', text)
        self.assertEqual(mp.parse_answer(text), [("set_device_value", {"entity_id": "3", "value": "1"})])

    def test_answer_and_not_a_command(self):
        self.assertEqual(mp.answer_text([]), "Не команда.<end_of_turn>")
        two = mp.answer_text([("run_script", {"script_id": "4"}), ("activate_scene", {"scene_id": "9"})])
        self.assertEqual(mp.parse_answer(two), [("run_script", {"script_id": "4"}), ("activate_scene", {"scene_id": "9"})])
        self.assertEqual(mp.count_call_markers(two), 2)

    def test_mixed_old_and_new_keep_order(self):
        text = ('<start_function_call>call:run_script{"script_id":"4"}<end_function_call>'
                "<start_function_call>set_device_state(7,turn_on)<end_function_call>")
        self.assertEqual([name for name, _ in mp.parse_answer(text)], ["run_script", "set_device_state"])
        self.assertEqual([a.name for a in intents.parse_calls(text)], ["run_script", "set_device_state"])

    def test_broken_call_is_counted_but_not_parsed(self):
        for text in ("<start_function_call>set_device_state(7,turn_on",
                     "<start_function_call>set_device_state(7,turn_on,bad)<end_function_call>",
                     "<start_function_call>set_device_state(service=turn_on,7)<end_function_call>"):
            with self.subTest(text=text):
                self.assertEqual(mp.parse_answer(text), [])
                self.assertEqual(mp.count_call_markers(text), 1)

    def test_markers_without_special_tokens(self):
        self.assertEqual(mp.count_call_markers("set_device_state(7,turn_on) run_script(3)"), 2)
        self.assertEqual(mp.count_call_markers('call:run_script{"script_id":"3"}'), 1)
        self.assertEqual(mp.count_call_markers("call:run_script(3)"), 1)
        self.assertEqual(mp.count_call_markers("Не команда."), 0)


class FullHouseStyleTest(unittest.TestCase):
    def test_full_prompt_does_not_depend_on_phrase(self):
        ents = [Entity(f"light.l{i}", f"Свет {i}", "Зал" if i % 2 else "Кухня", "light") for i in range(40)]
        ents.append(Entity("script.vecher", "Вечер", None, "script"))
        a, ha = mp.build(ents, {"зал": "Зал"}, all_areas=["Зал", "Кухня"])
        b, hb = mp.build(list(reversed(ents)), {"зал": "Зал"}, all_areas=["Кухня", "Зал"])
        self.assertEqual(a, b)
        self.assertEqual(ha, hb)
        self.assertEqual(len(ha), 41)


if __name__ == "__main__":
    unittest.main()
