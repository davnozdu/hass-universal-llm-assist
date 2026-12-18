"""The local intent engine: call parsing, prompts and the fast path.

Pure Python: no Home Assistant, no model. The GGUF and llama-server are covered by
the release checks and the smoke test on the target machine.
"""

import importlib.util
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"


# Modules use relative imports, so load them inside a throwaway package.
sys.modules.setdefault("ula_local", types.ModuleType("ula_local"))
sys.modules["ula_local"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_local.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while building the class
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


intent = _load("intents", "intents.py")
fast_path = _load("fast_path", "fast_path.py")
confirm = _load("confirm", "confirm.py")

ENTITIES = [
    intent.Entity("light.zal", "свет в зале", "зал", "light"),
    intent.Entity("light.spalnia", "свет в спальне", "спальня", "light"),
    intent.Entity("light.svet_kukhnia_nightlight", "ночник на кухне", "кухня", "light"),
    intent.Entity("media_player.televizor", "телевизор", "зал", "media_player"),
    intent.Entity("sensor.zal_temperature", "температура в зале", "зал", "sensor"),
    intent.Entity("scene.vecher", "вечер", "зал", "scene"),
    intent.Entity("script.google_zal_24", "Москва 24 в зале", "зал", "script"),
]


class ParseCallsTest(unittest.TestCase):
    def test_single_call(self):
        text = (
            '<start_function_call>call:set_device_state'
            '{"entity_id":"light.zal","service":"turn_on"}<end_function_call><end_of_turn>'
        )
        calls = intent.parse_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "set_device_state")
        self.assertEqual(calls[0].arguments, {"entity_id": "light.zal", "service": "turn_on"})

    def test_two_calls(self):
        text = (
            'call:set_device_state{"entity_id":"light.zal","service":"turn_on"}'
            'call:run_script{"script_id":"script.google_zal_24"}'
        )
        self.assertEqual(len(intent.parse_calls(text)), 2)

    def test_loose_dict_with_escapes(self):
        text = 'call:set_device_state{"entity_id": <escape>light.zal<escape>, "service": turn_off}'
        calls = intent.parse_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments, {"entity_id": "light.zal", "service": "turn_off"})

    def test_garbage_gives_nothing(self):
        self.assertEqual(intent.parse_calls("Включил свет."), [])


class PromptTest(unittest.TestCase):
    def test_prompt_lists_devices_and_areas(self):
        prompt = intent.system_prompt(ENTITIES)
        self.assertIn("light.zal", prompt)
        self.assertIn("зал", prompt)

    def test_tools_schema_has_every_tool(self):
        names = {tool["name"] for tool in intent.tools_schema(ENTITIES)}
        self.assertEqual(
            names,
            {
                "set_device_state",
                "set_brightness",
                "set_light_color",
                "set_device_value",
                "get_device_status",
                "media_control",
                "run_script",
                "activate_scene",
            },
        )

    def test_only_local_urls_are_accepted(self):
        """Loopback and the home network are fine; the internet is not."""
        for allowed in ("http://127.0.0.1:8080", "http://192.168.0.10:8080", "http://10.0.0.5:11434"):
            self.assertEqual(intent.ensure_local_url(allowed), allowed)
        for forbidden in ("https://api.openai.com", "http://8.8.8.8:80", "https://ollama.com/v1"):
            with self.assertRaises(ValueError):
                intent.ensure_local_url(forbidden)


class FastPathTest(unittest.TestCase):
    def calls(self, phrase):
        actions = fast_path.match(phrase, ENTITIES)
        return None if actions is None else [(a.name, a.arguments) for a in actions]

    def test_named_light(self):
        self.assertEqual(
            self.calls("выключи свет в зале"),
            [("set_device_state", {"entity_id": "light.zal", "service": "turn_off"})],
        )

    def test_case_and_punctuation(self):
        self.assertEqual(
            self.calls("Погаси, пожалуйста, свет в спальне!"),
            [("set_device_state", {"entity_id": "light.spalnia", "service": "turn_off"})],
        )

    def test_whole_house_means_lamps(self):
        self.assertEqual(
            self.calls("выключи весь свет в доме"),
            [("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_off"})],
        )

    def test_brightness_percent(self):
        self.assertEqual(
            self.calls("яркость 30 в спальне"),
            [("set_brightness", {"entity_id": "light.spalnia", "value": 30})],
        )

    def test_brightness_dim(self):
        self.assertEqual(
            self.calls("сделай тусклее на 20 в зале"),
            [("set_brightness", {"entity_id": "light.zal", "step": -20})],
        )

    def test_media_volume(self):
        self.assertEqual(
            self.calls("сделай громче телевизор"),
            [("media_control", {"entity_id": "media_player.televizor", "action": "volume_up"})],
        )

    def test_sensor_question(self):
        self.assertEqual(
            self.calls("какая температура в зале"),
            [("get_device_status", {"entity_id": "sensor.zal_temperature"})],
        )

    def test_delay(self):
        self.assertEqual(
            self.calls("выключи свет в зале через 10 минут"),
            [("set_device_state", {"entity_id": "light.zal", "service": "turn_off", "delay_min": 10})],
        )

    def test_free_wording_goes_to_the_model(self):
        self.assertIsNone(self.calls("сделай уютно как в кино"))


if __name__ == "__main__":
    unittest.main()



class ChannelScriptTest(unittest.TestCase):
    """Канал живёт сценарием: «включи Москва 24 в зале» и «... Москва 24 зал»."""

    def test_place_preposition_finds_the_channel(self):
        actions = fast_path.match("включи москва 24 в зале", ENTITIES)
        self.assertEqual([(item.name, item.arguments) for item in actions],
                         [("run_script", {"script_id": "script.google_zal_24"})])

    def test_channel_without_preposition(self):
        actions = fast_path.match("включи москва 24 зал", ENTITIES)
        self.assertEqual([(item.name, item.arguments) for item in actions],
                         [("run_script", {"script_id": "script.google_zal_24"})])

    def test_light_is_not_a_script(self):
        actions = fast_path.match("включи свет в зале", ENTITIES)
        self.assertEqual(actions[0].name, "set_device_state")
        self.assertTrue(actions[0].arguments["entity_id"].startswith("light."))


ROOMS_LIGHTS = [
    intent.Entity("light.svet_zal", "Свет в зале", "зал", "light"),
    intent.Entity("light.svet_zal_nightlight", "Свет в зале Ночник", "зал", "light"),
    intent.Entity("light.svet_zal_ambilight", "Свет в зале Ambilight", "зал", "light"),
]


ROOMS = [
    intent.Entity("light.svet_tualet_nightlight", "Свет туалет Ночник", "туалет", "light"),
    intent.Entity("light.svet_vanna", "Свет ванна", "ванная", "light"),
    intent.Entity("light.svet_vanna_nightlight", "Свет ванна Ночник", "ванная", "light"),
    intent.Entity("script.stop_zal", "Выключи зал", "зал", "script"),
]


class TwoRoomsTest(unittest.TestCase):
    """«Включи свет в туалете и в ванной» — две комнаты в одной фразе."""

    def test_two_rooms_turn_on(self):
        actions = fast_path.match("включи свет в туалете и в ванной", ROOMS)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].name, "set_device_state")
        self.assertEqual(actions[0].arguments["service"], "turn_on")
        self.assertEqual(sorted(actions[0].arguments["entity_ids"]),
                         ["light.svet_tualet_nightlight", "light.svet_vanna"])

    def test_two_rooms_turn_off(self):
        actions = fast_path.match("выключи свет в туалете и в ванной", ROOMS)
        self.assertEqual(actions[0].arguments["service"], "turn_off")
        self.assertEqual(len(actions[0].arguments["entity_ids"]), 2)

    def test_second_room_without_preposition(self):
        actions = fast_path.match("включи свет в туалете и ванной", ROOMS)
        self.assertEqual(sorted(actions[0].arguments["entity_ids"]),
                         ["light.svet_tualet_nightlight", "light.svet_vanna"])

    def test_second_room_without_preposition_for_nightlights(self):
        actions = fast_path.match("включи ночник в туалете и ванной", ROOMS)
        self.assertEqual(sorted(actions[0].arguments["entity_ids"]),
                         ["light.svet_tualet_nightlight", "light.svet_vanna_nightlight"])

    def test_device_after_and_is_not_a_room(self):
        # «... и телевизор» — это прибор, а не вторая комната: глагол один на обе части.
        actions = fast_path.match("включи свет в зале и телевизор", ENTITIES)
        self.assertEqual(
            [(a.arguments["entity_id"], a.arguments["service"]) for a in actions],
            [("light.zal", "turn_on"), ("media_player.televizor", "turn_on")],
        )

    def test_verb_is_not_a_device_name(self):
        # В доме есть сценарий «Выключи зал»: глагол не должен уводить фразу на него.
        actions = fast_path.match("выключи свет в туалете", ROOMS)
        self.assertEqual(actions[0].arguments["entity_id"], "light.svet_tualet_nightlight")
        self.assertEqual(actions[0].arguments["service"], "turn_off")


class SteerLightTest(unittest.TestCase):
    """Модель берёт ночник, когда просили лампу — поправляем на лампу."""

    def test_nightlight_becomes_lamp(self):
        actions = [intent.Action("set_device_state", {"entity_id": "light.svet_zal_nightlight", "service": "turn_on"})]
        fixed = fast_path.steer_light("включи лампу в зале", actions, ROOMS_LIGHTS)
        self.assertEqual(fixed[0].arguments["entity_id"], "light.svet_zal")

    def test_nightlight_stays_when_asked_nightlight(self):
        actions = [intent.Action("set_device_state", {"entity_id": "light.svet_zal_nightlight", "service": "turn_on"})]
        fixed = fast_path.steer_light("включи ночник в зале", actions, ROOMS_LIGHTS)
        self.assertEqual(fixed[0].arguments["entity_id"], "light.svet_zal_nightlight")


class ConfirmStartTest(unittest.TestCase):
    """«Да. И дальше человек говорит своё» — это всё ещё «да»."""

    def test_affirmation_with_tail(self):
        self.assertTrue(confirm.is_affirmation_start("Да. Вот сейчас задумался"))
        self.assertFalse(confirm.is_affirmation("Да. Вот сейчас задумался"))

    def test_negation_with_tail(self):
        self.assertTrue(confirm.is_negation_start("Нет, не надо"))
        self.assertFalse(confirm.is_negation_start("Да, всё верно"))


class SensorPickTest(unittest.TestCase):
    """«Какая влажность» не должна отвечать про батарейку датчика дыма."""

    HOUSE = [
        intent.Entity("sensor.smoke_spalnia_battery", "Датчик дыма спальня Батарея", "спальня", "sensor"),
        intent.Entity("sensor.spalnia_humidity", "Влажность спальня", "спальня", "sensor"),
        intent.Entity("sensor.spalnia_temperature", "Температура спальня", "спальня", "sensor"),
    ]

    def calls(self, phrase):
        actions = fast_path.match(phrase, self.HOUSE)
        return [(a.name, a.arguments) for a in actions or []]

    def test_humidity(self):
        self.assertEqual(
            self.calls("какая влажность в спальне"),
            [("get_device_status", {"entity_id": "sensor.spalnia_humidity"})],
        )

    def test_temperature(self):
        self.assertEqual(
            self.calls("какая температура в спальне"),
            [("get_device_status", {"entity_id": "sensor.spalnia_temperature"})],
        )


class StateSpeechTest(unittest.TestCase):
    """Отвалившийся датчик не должен читаться как «unavailable %»."""

    class _State:
        def __init__(self, entity_id, value, attributes=None):
            self.entity_id = entity_id
            self.domain = entity_id.split(".")[0]
            self.name = attributes.get("friendly_name", entity_id) if attributes else entity_id
            self.state = value
            self.attributes = attributes or {}

    def test_unavailable_sensor(self):
        state = self._State(
            "sensor.spalnia_humidity",
            "unavailable",
            {"unit_of_measurement": "%", "friendly_name": "Спальня Влажность"},
        )
        self.assertEqual(intent.state_speech(state), "Спальня Влажность: сейчас нет данных.")

    def test_unavailable_light(self):
        state = self._State("light.spalnia", "unavailable", {"friendly_name": "Свет спальня"})
        self.assertEqual(intent.state_speech(state), "Свет спальня: сейчас недоступно.")

    def test_normal_sensor(self):
        state = self._State("sensor.zal_temperature", "21.5", {"unit_of_measurement": "°C"})
        self.assertEqual(intent.state_speech(state), "sensor.zal_temperature: 21,5 °C")


class ServiceSensorTest(unittest.TestCase):
    """Служебные датчики не идут в промпт: голосом о них не спрашивают."""

    def test_junk_is_filtered(self):
        for entity_id in (
            "sensor.pixel_watch_5_battery_level",
            "sensor.lenta1_rssi",
            "sensor.sonoff_s26_myplug_my_sonoff_s26_rozetka1_connected_ssid",
            "sensor.nas702ac4_volume_used_hdd1",
            "sensor.backup_last_successful_automatic_backup",
            "sensor.datchik_dvizheniia_kukhnia_temperatura_ustroistva",
            "sensor.libenska_a_stop_location_latitude",
            "sensor.datchik_dvizheniia_kukhnia_batareia",
            "sensor.ikea_zal_vremia_raboty_filtra",
            "sensor.magichome_zj_rgbw_koridor_unknown_ip_address",
        ):
            self.assertTrue(intent.is_service_sensor(entity_id), entity_id)

    def test_real_measurements_stay(self):
        for entity_id in (
            "sensor.spalnia_temperature",
            "sensor.zal_humidity",
            "sensor.ikea_zal_pm2_5",
            "sensor.datchik_dvizheniia_kukhnia_osveshchennost",
            "sensor.xiaomi_cooker_remaining_minutes",
            "sensor.sun_next_dawn",
        ):
            self.assertFalse(intent.is_service_sensor(entity_id), entity_id)


class ShortReplyTest(unittest.TestCase):
    """Локальная модель не умеет говорить: на команду отвечаем «Выполнено локально»."""

    def test_command_gets_short_reply(self):
        self.assertEqual(
            intent.command_speech("set_device_state", "Включаю свет в зале.", short=True),
            intent.SHORT_REPLY,
        )

    def test_missing_sensor_in_room_is_a_refusal(self):
        """На кухне датчика нет — не отвечаем температурой системы NAS и не лампой."""
        entities = [
            intent.Entity("sensor.nas702ac4_temperature", "NAS702AC4 Температура системы", "", "sensor"),
            intent.Entity("light.lenta1_temperature", "Lenta1 Temperature", "", "light"),
            intent.Entity("sensor.spalnia_temperature", "Спальня Температура", "Спальня", "sensor"),
        ]
        self.assertIsNone(fast_path.match("какая температура на кухне", entities))

    def test_sensor_from_the_named_room(self):
        entities = [
            intent.Entity("sensor.nas702ac4_temperature", "NAS702AC4 Температура системы", "", "sensor"),
            intent.Entity("sensor.zal_temperature", "Зал Температура", "Гостиная", "sensor"),
        ]
        actions = fast_path.match("какая температура в гостиной", entities)
        self.assertEqual(actions[0].arguments["entity_id"], "sensor.zal_temperature")

    def test_status_keeps_the_reading(self):
        self.assertEqual(
            intent.command_speech("get_device_status", "Спальня Влажность: 43 %.", short=True),
            "Спальня Влажность: 43 %.",
        )

    def test_long_reply_when_not_short(self):
        self.assertEqual(
            intent.command_speech("set_device_state", "Включаю свет в зале."),
            "Включаю свет в зале.",
        )


class ChoiceTest(unittest.TestCase):
    """Выбор устройства: место и слово важнее самого длинного совпадения."""

    HOUSE = [
        intent.Entity("light.zal", "Зал", "Гостиная", "light"),
        intent.Entity("light.zal_2", "Зал второй", "Гостиная", "light"),
        intent.Entity("light.svet_vanna_nightlight", "Свет ванна Ночник", "Ванная", "light"),
        intent.Entity("light.svet_zal_nightlight", "Свет в зале Ночник", "", "light"),
        intent.Entity("light.spalnia", "Спальня", "Спальня", "light"),
        intent.Entity(
            "sensor.datchik_dvizheniia_vanna_osveshchennost",
            "Датчик движения Ванна Освещенность",
            "Ванная",
            "sensor",
        ),
        intent.Entity("sensor.spalnia_humidity", "Спальня Влажность", "Спальня", "sensor"),
    ]

    def calls(self, phrase):
        actions = fast_path.match(phrase, self.HOUSE)
        return None if actions is None else [(a.name, a.arguments) for a in actions]

    def test_nightlight_comes_from_the_named_room(self):
        """«ночник в ванной» — это ночник в ванной, а не первый попавшийся ночник."""
        self.assertEqual(
            self.calls("включи ночник в ванной"),
            [("set_device_state", {"entity_id": "light.svet_vanna_nightlight", "service": "turn_on"})],
        )

    def test_unknown_room_is_silent(self):
        """В доме нет гаража — угадывать чужой прибор нельзя, решает модель."""
        self.assertIsNone(self.calls("включи ночник в гараже"))

    def test_room_without_lamp_does_not_turn_off_the_house(self):
        """«потуши свет в гараже» не должно гасить весь дом."""
        self.assertIsNone(self.calls("потуши свет в гараже"))

    def test_whole_house_still_works_without_a_room(self):
        self.assertEqual(
            self.calls("выключи свет"),
            [("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_off"})],
        )

    def test_second_light_is_the_paired_entity(self):
        """«второй свет в зале» — это zal_2, у парных устройств есть суффикс."""
        self.assertEqual(
            self.calls("выключи второй свет в зале"),
            [("set_device_state", {"entity_id": "light.zal_2", "service": "turn_off"})],
        )

    def test_lamp_is_not_a_nightlight(self):
        self.assertEqual(
            self.calls("включи лампу в спальне"),
            [("set_device_state", {"entity_id": "light.spalnia", "service": "turn_on"})],
        )

    def test_status_of_a_device_is_not_a_sensor(self):
        """«что с ночником в ванной» — вопрос про ночник, а не про датчик движения."""
        self.assertEqual(
            self.calls("что с ночник в ванной"),
            [("get_device_status", {"entity_id": "light.svet_vanna_nightlight"})],
        )


class MassGuardTest(unittest.TestCase):
    """Массовый вызов от модели допустим только по явной просьбе."""

    def test_all_kept_when_asked(self):
        action = intent.Action("set_device_state", {"entity_id": "all", "service": "turn_off"})
        self.assertEqual(len(fast_path.drop_mass([action], "выключи свет")), 1)

    def test_all_dropped_for_unrelated_question(self):
        action = intent.Action("set_device_state", {"entity_id": "all", "service": "turn_on"})
        self.assertEqual(fast_path.drop_mass([action], "какая погода в Риме"), [])

    def test_single_target_survives(self):
        action = intent.Action("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})
        self.assertEqual(len(fast_path.drop_mass([action], "какая погода в Риме")), 1)


class HouseNameTest(unittest.TestCase):
    """Выбор прибора по настоящим именам: русское имя важнее поля area.

    Проверки на живом доме: лампа «Свет в зале» проигрывала сущности «Зал»
    из реестра, а «какая температура в спальне» уходила в датчик увлажнителя.
    """

    HOUSE = [
        intent.Entity("light.yeelight_ceiling20", "Свет в зале", None, "light"),
        intent.Entity("light.zal", "Зал", "Гостиная", "light"),
        intent.Entity("light.zal_2", "Увлажнитель Зал", "Гостиная", "light"),
        intent.Entity("light.svet_zal_nightlight", "Свет в зале Ночник", None, "light"),
        intent.Entity("sensor.spalnia_temperature", "Спальня Температура", None, "sensor"),
        intent.Entity("sensor.spalnia_humidity_2", "Увлажнитель спальня Humidity", "Спальня", "sensor"),
        intent.Entity("sensor.nas702ac4_system_temperature", "NAS702AC4 Температура системы", "Кухня", "sensor"),
    ]

    def calls(self, phrase):
        actions = fast_path.match(phrase, self.HOUSE)
        return None if actions is None else [(a.name, a.arguments) for a in actions]

    def test_whole_room_light_covers_every_lamp(self):
        # «Свет в зале» — это потолочный свет; ночник и ambilight ждут в запасе
        # и гасятся, только если основное уже погашено (см. RoomLightTest).
        calls = self.calls("выключи свет в зале")
        self.assertEqual(calls[0][0], "set_device_state")
        ids = calls[0][1].get("entity_ids") or [calls[0][1]["entity_id"]]
        self.assertEqual(calls[0][1]["service"], "turn_off")
        self.assertIn("light.yeelight_ceiling20", ids)
        self.assertIn("light.svet_zal_nightlight", calls[0][1]["fallback_ids"])
        self.assertNotIn("light.svet_zal_nightlight", ids)
        # «Зал» и «Увлажнитель Зал» светом не считаются.
        self.assertNotIn("light.zal", ids)
        self.assertNotIn("light.zal_2", ids)

    def test_lamp_is_the_same_request_as_light(self):
        self.assertEqual(self.calls("включи лампу в зале"), self.calls("включи свет в зале"))

    def test_humidifier_is_not_light(self):
        self.assertEqual(
            self.calls("включи увлажнитель в зале"),
            [("set_device_state", {"entity_id": "light.zal_2", "service": "turn_on"})],
        )
        self.assertNotIn(
            "light.zal_2",
            str(self.calls("включи свет в зале")),
        )

    def test_room_temperature_is_not_humidifier_temperature(self):
        self.assertEqual(
            self.calls("какая температура в спальне"),
            [("get_device_status", {"entity_id": "sensor.spalnia_temperature"})],
        )

    def test_host_temperature_is_not_a_room_measurement(self):
        self.assertIsNone(self.calls("какая температура на кухне"))

    def test_twins_are_only_what_worth_asking(self):
        # «Свет коридор» и «Свет коридор 2» человек различит только номером.
        twins = [
            intent.Entity("light.a", "Свет коридор", "Коридор", "light"),
            intent.Entity("light.b", "Свет коридор 2", "Коридор", "light"),
        ]
        self.assertTrue(fast_path.numbered_twins(twins))
        # Разные названия — это сомнение: его разбирает модель, а не переспрос.
        different = [
            intent.Entity("light.a", "Свет коридор", "Коридор", "light"),
            intent.Entity("light.b", "Лампа коридор", "Коридор", "light"),
        ]
        self.assertFalse(fast_path.numbered_twins(different))
        self.assertFalse(fast_path.numbered_twins(twins[:1]))


class QuestionDoesNotSwitchTest(unittest.TestCase):
    """Вопрос про измерение не должен ничего включать."""

    def test_turn_on_is_dropped_on_a_measurement_question(self):
        actions = [intent.Action("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
        self.assertEqual(fast_path.drop_switch_on_question(actions, "какая температура на кухне"), [])

    def test_sensor_read_survives(self):
        actions = [intent.Action("get_device_status", {"entity_id": "sensor.zal_temperature"})]
        self.assertEqual(len(fast_path.drop_switch_on_question(actions, "какая температура в зале")), 1)

    def test_zone_status_is_not_an_answer_about_temperature(self):
        actions = [intent.Action("get_device_status", {"entity_id": "all"})]
        self.assertEqual(fast_path.drop_switch_on_question(actions, "какая температура на кухне"), [])

    def test_explicit_command_keeps_its_action(self):
        actions = [intent.Action("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
        self.assertEqual(len(fast_path.drop_switch_on_question(actions, "включи свет и скажи температуру")), 1)


class RoomLightTest(unittest.TestCase):
    """«Выключи свет на кухне» — это свет, а не заодно ночник."""

    HOUSE = [
        intent.Entity("light.unknown", "Свет кухня", "кухня", "light"),
        intent.Entity("light.svet_kukhnia_nightlight", "Свет кухня Ночник", "кухня", "light"),
        intent.Entity("light.svet_zal", "Свет в зале", "зал", "light"),
        intent.Entity("light.svet_zal_nightlight", "Свет в зале Ночник", "зал", "light"),
        intent.Entity("light.unknown_ambilight", "Свет в зале Ambilight", "зал", "light"),
    ]

    def test_kitchen_light_does_not_touch_the_nightlight(self):
        actions = fast_path.match("выключи свет на кухне", self.HOUSE)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].arguments["entity_id"], "light.unknown")
        self.assertEqual(actions[0].arguments["fallback_ids"], ["light.svet_kukhnia_nightlight"])

    def test_turning_on_has_no_spare_list(self):
        actions = fast_path.match("включи свет на кухне", self.HOUSE)
        self.assertEqual(actions[0].arguments["entity_id"], "light.unknown")
        self.assertNotIn("fallback_ids", actions[0].arguments)

    def test_extra_lights_wait_in_reserve(self):
        actions = fast_path.match("выключи свет в зале", self.HOUSE)
        self.assertEqual(actions[0].arguments["entity_id"], "light.svet_zal")
        # Ночник — запасной; ленты и подсветка в «свете комнаты» не участвуют никогда.
        self.assertEqual(actions[0].arguments["fallback_ids"], ["light.svet_zal_nightlight"])

    def test_named_nightlight_goes_to_the_nightlight(self):
        actions = fast_path.match("выключи ночник на кухне", self.HOUSE)
        self.assertEqual(actions[0].arguments["entity_id"], "light.svet_kukhnia_nightlight")


class SpareLightTest(unittest.TestCase):
    """Ночник гасится фразой «выключи свет», только если основное уже погашено."""

    def test_main_light_on_keeps_spare_alone(self):
        on = {"light.svet_zal"}
        self.assertEqual(
            fast_path.pick_fallback(["light.svet_zal"], ["light.svet_zal_nightlight"], on.__contains__, "turn_off"),
            [],
        )

    def test_dark_main_light_gives_way_to_nightlight(self):
        on = {"light.svet_zal_nightlight"}
        self.assertEqual(
            fast_path.pick_fallback(["light.svet_zal"], ["light.svet_zal_nightlight"], on.__contains__, "turn_off"),
            ["light.svet_zal_nightlight"],
        )

    def test_turning_on_never_touches_the_spare(self):
        on: set[str] = set()
        self.assertEqual(
            fast_path.pick_fallback(["light.svet_zal"], ["light.svet_zal_nightlight"], on.__contains__, "turn_on"),
            [],
        )
