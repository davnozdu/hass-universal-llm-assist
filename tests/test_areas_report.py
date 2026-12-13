"""Разбор бездомных сущностей: чистые функции, без привязки к дому."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("areas_report", ROOT / "areas_report.py")
areas_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(areas_report)

AREAS = [
    {"id": "spalnia", "name": "Спальня", "aliases": []},
    {"id": "kukhnia", "name": "Кухня", "aliases": ["kitchen"]},
    {"id": "gostinaia", "name": "Гостиная", "aliases": []},
]


def entity(entity_id, name=None, device_id=None, category=None):
    return {
        "entity_id": entity_id,
        "name": name,
        "original_name": name,
        "device_id": device_id,
        "entity_category": category,
    }


class SkeletonTests(unittest.TestCase):
    def test_russian_and_latin_word_give_same_root(self):
        self.assertEqual(areas_report.skeleton("спальня"), areas_report.skeleton("spalnya"))

    def test_roots_are_consonants(self):
        self.assertEqual(areas_report.skeleton("Кухня"), "kkhn")


class ProposeTests(unittest.TestCase):
    def test_entity_id_points_to_area(self):
        ready, linked, ambiguous, unknown, service = areas_report.propose(
            [entity("sensor.spalnia_temperature", "Temperature")], [], AREAS
        )
        self.assertEqual([item[1] for item in ready], ["spalnia"])
        self.assertFalse(linked or ambiguous or unknown or service)

    def test_area_alias_is_used(self):
        ready, _, _, _, _ = areas_report.propose([entity("light.kitchen_main", "Main light")], [], AREAS)
        self.assertEqual([item[1] for item in ready], ["kukhnia"])

    def test_two_areas_is_ambiguous(self):
        ready, _, ambiguous, _, _ = areas_report.propose(
            [entity("sensor.kukhnia_spalnia_temperature", "кухня спальня")], [], AREAS
        )
        self.assertFalse(ready)
        self.assertEqual(len(ambiguous), 1)

    def test_service_entities_are_skipped(self):
        ready, linked, _, unknown, service = areas_report.propose(
            [
                entity("sensor.spalnia_rssi", "Спальня RSSI"),
                entity("button.spalnia_reset", "Спальня сброс", category="config"),
                entity("update.spalnia_firmware", "Спальня прошивка"),
            ],
            [],
            AREAS,
        )
        self.assertFalse(ready or linked or unknown)
        self.assertEqual(len(service), 3)

    def test_device_area_covers_entities(self):
        devices = [{"id": "dev1", "area_id": "spalnia", "name": "Лампа"}]
        ready, linked, _, _, _ = areas_report.propose(
            [entity("light.x", "Лампа", device_id="dev1")], devices, AREAS
        )
        self.assertFalse(ready or linked)

    def test_device_name_gives_area(self):
        devices = [{"id": "dev2", "area_id": None, "name": "Свет кухня"}]
        ready, _, _, _, _ = areas_report.propose(
            [entity("light.y", "Ночник", device_id="dev2")], devices, AREAS
        )
        self.assertEqual([item[1] for item in ready], ["kukhnia"])

    def test_unknown_stays_unknown(self):
        ready, linked, ambiguous, unknown, _ = areas_report.propose(
            [entity("light.z", "Люстра")], [], AREAS
        )
        self.assertFalse(ready or linked or ambiguous)
        self.assertEqual(len(unknown), 1)


class LinkTests(unittest.TestCase):
    """Подсказки по связям: комната из соседей, прибора и похожего имени."""

    def test_sibling_entity_area_is_inherited(self):
        # Две сущности одного прибора: у одной зона есть, вторая бездомная.
        entities = [
            {"entity_id": "media_player.googletv4635", "name": None, "device_id": "dev", "area_id": "spalnia"},
            {"entity_id": "media_player.googletv4635_cast", "name": None, "device_id": "dev", "area_id": None},
        ]
        devices = [{"id": "dev", "area_id": None, "name": "Google TV"}]
        ready, linked, _, unknown, _ = areas_report.propose(entities, devices, AREAS)
        self.assertEqual([(item[0]["entity_id"], item[1], item[2]) for item in linked],
                         [("media_player.googletv4635_cast", "spalnia", "по прибору")])
        self.assertFalse(ready or unknown)

    def test_device_with_same_name_gives_area(self):
        # Телевизор без прибора, но прибор «Телевизор» уже стоит в гостиной.
        entities = [{"entity_id": "media_player.televizor", "name": None, "device_id": None, "area_id": None}]
        devices = [{"id": "t1", "area_id": "gostinaia", "name": "Телевизор"}]
        _, linked, _, unknown, _ = areas_report.propose(entities, devices, AREAS)
        self.assertEqual([item[1] for item in linked], ["gostinaia"])
        self.assertFalse(unknown)

    def test_similar_placed_name_gives_area(self):
        # У размещённой розетки и новой сущности общее имя прибора: «fountain».
        entities = [
            {"entity_id": "switch.fountain_35l_power", "name": "Питание", "device_id": None, "area_id": "kukhnia"},
            {"entity_id": "switch.fountain_35l_led", "name": "Подсветка", "device_id": None, "area_id": None},
        ]
        _, linked, _, unknown, _ = areas_report.propose(entities, [], AREAS)
        self.assertEqual([item[1] for item in linked], ["kukhnia"])
        self.assertFalse(unknown)

    def test_generic_words_do_not_link(self):
        # «Ночник» без комнаты не привязывается к первому попавшемуся ночнику.
        entities = [
            {"entity_id": "light.kukhnia_nightlight", "name": "Ночник", "device_id": None, "area_id": "kukhnia"},
            {"entity_id": "light.something_nightlight", "name": "Ночник", "device_id": None, "area_id": None},
        ]
        _, linked, _, unknown, _ = areas_report.propose(entities, [], AREAS)
        self.assertFalse(linked)
        self.assertEqual(len(unknown), 1)


if __name__ == "__main__":
    unittest.main()
