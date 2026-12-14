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
fast_path = _load("fast_path", "fast_path.py")


class SensorQuestionTests(unittest.TestCase):
    """Вопрос о датчике: комната решает раньше техники."""

    ENTITIES = [
        intents.Entity("sensor.zal_temperature", "Mi Temperature and Humidity Monitor", "Зал", "sensor"),
        intents.Entity("sensor.zal_temperature_2", "Увлажнитель Зал Temperature", "Гостиная", "sensor"),
        intents.Entity("sensor.zal_humidity_2", "Увлажнитель Зал Humidity", "Гостиная", "sensor"),
        intents.Entity("sensor.spalnia_temperature", "Спальня Температура", None, "sensor"),
    ]

    def test_room_area_beats_appliance_rule(self):
        # В «Гостиной» живёт только датчик увлажнителя — он и отвечает за комнату.
        found = fast_path.pick_sensor("какая температура в гостиной", self.ENTITIES)
        self.assertEqual(found.entity_id, "sensor.zal_temperature_2")

    def test_room_in_name_still_wins(self):
        found = fast_path.pick_sensor("какая температура в спальне", self.ENTITIES)
        self.assertEqual(found.entity_id, "sensor.spalnia_temperature")

    def test_humidity_question_takes_humidity_sensor(self):
        found = fast_path.pick_sensor("какая влажность в гостиной", self.ENTITIES)
        self.assertEqual(found.entity_id, "sensor.zal_humidity_2")

    def test_unknown_room_gives_nothing(self):
        self.assertIsNone(fast_path.pick_sensor("какая температура в бане", self.ENTITIES))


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

    def test_air_and_light_sensors_are_shown(self):
        # «какое качество воздуха», «насколько светло» — модель v5 обучена на этих датчиках.
        for kind in ("pm25", "illuminance"):
            with self.subTest(kind=kind):
                self.assertTrue(
                    intents.usable_for_voice(
                        entity_id="sensor.zal_x", domain="sensor", device_class=kind
                    )
                )

    def test_other_sensors_are_hidden(self):
        for kind in (None, "timestamp", "battery", "signal_strength"):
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


class DuplicateCollapseTests(unittest.TestCase):
    def item(self, entity_id, name, area, domain="sensor", state="21", kind="temperature"):
        return {
            "entity_id": entity_id,
            "name": name,
            "area": area,
            "domain": domain,
            "state": state,
            "device_class": kind if domain == "sensor" else None,
        }

    def test_same_name_keeps_working_one(self):
        # Родной BLE-датчик выключен, дубль от увлажнителя работает.
        rows = [
            self.item("sensor.zal_temperature", "Зал Температура", "Зал", state="unavailable"),
            self.item("sensor.zal_temperature_2", "Зал Температура", "Зал", state="21"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual([row["entity_id"] for row in kept], ["sensor.zal_temperature_2"])

    def test_both_working_keeps_original(self):
        rows = [
            self.item("sensor.zal_temperature_2", "Зал Температура", "Зал", state="21"),
            self.item("sensor.zal_temperature", "Зал Температура", "Зал", state="22"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual([row["entity_id"] for row in kept], ["sensor.zal_temperature"])

    def test_different_rooms_are_not_duplicates(self):
        rows = [
            self.item("sensor.zal_temperature", "Температура", "Зал"),
            self.item("sensor.spalnia_temperature", "Температура", "Спальня"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual(len(kept), 2)

    def test_different_kinds_are_not_duplicates(self):
        # Температура и влажность одной комнаты — разные датчики.
        rows = [
            self.item("sensor.zal_temperature", "Зал Температура", "Зал", kind="temperature"),
            self.item("sensor.zal_humidity", "Зал Влажность", "Зал", kind="humidity"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual(len(kept), 2)

    def test_same_kind_and_room_collapses_even_with_other_names(self):
        # Имена разные («Зал Температура» и «Увлажнитель Зал»), смысл один: температура в зале.
        rows = [
            self.item("sensor.zal_temperature", "Зал Температура", "Зал", state="unavailable"),
            self.item("sensor.zal_temperature_2", "Увлажнитель Зал", "Зал", state="21"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual([row["entity_id"] for row in kept], ["sensor.zal_temperature_2"])

    def test_dead_sensor_without_duplicate_stays(self):
        # Единственный датчик комнаты выключен: пусть модель честно скажет «нет данных».
        rows = [self.item("sensor.spalnia_temperature", "Спальня Температура", "Спальня", state="unavailable")]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual(len(kept), 1)

    def test_learned_entity_survives(self):
        # Выученная команда смотрит на выключенный датчик — он обязан остаться.
        rows = [
            self.item("sensor.zal_temperature", "Зал Температура", "Зал", state="unavailable"),
            self.item("sensor.zal_temperature_2", "Зал Температура", "Зал", state="21"),
        ]
        kept = intents.collapse_duplicates(rows, {"sensor.zal_temperature"})
        self.assertEqual([row["entity_id"] for row in kept], ["sensor.zal_temperature"])

    def test_media_player_duplicates_collapse(self):
        rows = [
            self.item("media_player.sony_xr_65a90j", "SONY XR-65A90J", "Зал", domain="media_player"),
            self.item("media_player.sony_xr_65a90j_2", "SONY XR-65A90J", "Зал", domain="media_player"),
            self.item("media_player.sony_xr_65a90j_3", "SONY XR-65A90J", "Зал", domain="media_player"),
        ]
        kept = intents.collapse_duplicates(rows)
        self.assertEqual([row["entity_id"] for row in kept], ["media_player.sony_xr_65a90j"])


class AreaAliasTests(unittest.TestCase):
    def test_parses_pairs(self):
        parsed = fast_path.parse_area_aliases("зал = Гостиная\n\n# служебное\nсалон = Зал")
        self.assertEqual(parsed, {"зал": "Гостиная", "салон": "Зал"})

    def test_ignores_broken_lines(self):
        self.assertEqual(fast_path.parse_area_aliases("зал -> Гостиная\n= Зал\nзал ="), {})

    def test_rewrites_place_word_to_area_root(self):
        text = fast_path.apply_area_aliases("какая температура в зале", {"зал": "Гостиная"})
        self.assertEqual(text, "какая температура в гостин")

    def test_alias_points_sensor_to_other_area(self):
        # Зона называется «Гостиная», а человек говорит «зал»: синоним находит датчик.
        entities = [
            intents.Entity("sensor.kukhnia_temperature", "Кухня Температура", "Кухня", "sensor"),
            intents.Entity("sensor.zal_temperature", "Гостиная Температура", "Гостиная", "sensor"),
        ]
        found = fast_path.pick_sensor(
            fast_path.apply_area_aliases(
                fast_path.normalize("какая температура в зале"), {"зал": "Гостиная"}
            ),
            entities,
        )
        self.assertEqual(found.entity_id, "sensor.zal_temperature")

    def test_no_alias_keeps_original_meaning(self):
        # В доме зал и гостиная разные: без синонима ничего не склеивается.
        entities = [
            intents.Entity("sensor.zal_temperature", "Зал Температура", "Зал", "sensor"),
            intents.Entity("sensor.gostinaia_temperature", "Гостиная Температура", "Гостиная", "sensor"),
        ]
        found = fast_path.pick_sensor(fast_path.normalize("какая температура в зале"), entities)
        self.assertEqual(found.entity_id, "sensor.zal_temperature")


class ScriptMatchTests(unittest.TestCase):
    """Сценарии по имени: синоним комнаты не должен ломать название канала."""

    def setUp(self):
        self.entities = [
            intents.Entity("script.google_zal_24", "Москва 24 в зале", None, "script"),
            intents.Entity("script.google_spalnya_24", "Google spalnya Москва 24", None, "script"),
            intents.Entity("script.sunrise_effect", "Sunrise Effect", None, "script"),
            intents.Entity("light.svet_kukhnia", "Свет кухня", "Кухня", "light"),
        ]

    def test_script_name_survives_area_alias(self):
        # «зал» — синоним «Гостиной», но в названии канала стоит «в зале»: шаблон
        # обязан попробовать исходную фразу, иначе канал не находится.
        action = fast_path.match(
            fast_path.normalize("включи москва 24 в зале"), self.entities, {"зал": "Гостиная"}
        )
        self.assertEqual(action[0].arguments["script_id"], "script.google_zal_24")

    def test_sunrise_is_not_a_light_command(self):
        # «рассвет» содержит «свет», но это сценарий, а не команда включить свет.
        action = fast_path.match(fast_path.normalize("запусти рассвет"), self.entities)
        self.assertEqual(action[0].arguments["script_id"], "script.sunrise_effect")

    def test_light_word_still_works(self):
        self.assertTrue(fast_path.mentions_light("включи свет"))
        self.assertTrue(fast_path.mentions_light("выключи весь свет"))
        self.assertFalse(fast_path.mentions_light("запусти рассвет"))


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
