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
        ready, ambiguous, unknown, service = areas_report.propose(
            [entity("sensor.spalnia_temperature", "Temperature")], [], AREAS
        )
        self.assertEqual([item[1] for item in ready], ["spalnia"])
        self.assertFalse(ambiguous or unknown or service)

    def test_area_alias_is_used(self):
        ready, _, _, _ = areas_report.propose([entity("light.kitchen_main", "Main light")], [], AREAS)
        self.assertEqual([item[1] for item in ready], ["kukhnia"])

    def test_two_areas_is_ambiguous(self):
        ready, ambiguous, _, _ = areas_report.propose(
            [entity("sensor.kukhnia_spalnia_temperature", "кухня спальня")], [], AREAS
        )
        self.assertFalse(ready)
        self.assertEqual(len(ambiguous), 1)

    def test_service_entities_are_skipped(self):
        ready, _, unknown, service = areas_report.propose(
            [
                entity("sensor.spalnia_rssi", "Спальня RSSI"),
                entity("button.spalnia_reset", "Спальня сброс", category="config"),
                entity("update.spalnia_firmware", "Спальня прошивка"),
            ],
            [],
            AREAS,
        )
        self.assertFalse(ready or unknown)
        self.assertEqual(len(service), 3)

    def test_device_area_covers_entities(self):
        devices = [{"id": "dev1", "area_id": "spalnia", "name": "Лампа"}]
        ready, _, _, _ = areas_report.propose([entity("light.x", "Лампа", device_id="dev1")], devices, AREAS)
        self.assertFalse(ready)

    def test_device_name_gives_area(self):
        devices = [{"id": "dev2", "area_id": None, "name": "Свет кухня"}]
        ready, _, _, _ = areas_report.propose([entity("light.y", "Ночник", device_id="dev2")], devices, AREAS)
        self.assertEqual([item[1] for item in ready], ["kukhnia"])

    def test_unknown_stays_unknown(self):
        ready, ambiguous, unknown, _ = areas_report.propose([entity("light.z", "Люстра")], [], AREAS)
        self.assertFalse(ready or ambiguous)
        self.assertEqual(len(unknown), 1)


if __name__ == "__main__":
    unittest.main()
