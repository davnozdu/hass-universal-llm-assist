"""Подписи сценариев и сцен: разбор последовательностей и списков сущностей."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components" / "universal_llm_assist"
spec = importlib.util.spec_from_file_location("catalog", ROOT / "catalog.py")
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)

NAMES = {
    "light.svet_kukhnia": "Свет кухня",
    "light.nochnik_koridor": "Ночник коридор",
    "media_player.google_kukhnia": "Google кухня",
    "cover.shtora_zal": "Штора зал",
}


def name_of(entity_id):
    return NAMES.get(entity_id, entity_id.split(".", 1)[-1])


class StepTests(unittest.TestCase):
    def test_light_and_media(self):
        sequence = [
            {"service": "light.turn_on", "entity_id": ["light.svet_kukhnia", "light.nochnik_koridor"]},
            {"service": "media_player.media_play", "target": {"entity_id": "media_player.google_kukhnia"}},
        ]
        self.assertEqual(
            catalog.describe_steps(sequence, name_of),
            "свет вкл: Свет кухня, Ночник коридор; медиа играть: Google кухня",
        )

    def test_turn_off_and_cover(self):
        sequence = [
            {"service": "light.turn_off", "entity_id": "light.svet_kukhnia"},
            {"service": "cover.close_cover", "entity_id": "cover.shtora_zal"},
        ]
        self.assertEqual(catalog.describe_steps(sequence, name_of), "свет выкл: Свет кухня; шторы закрыть: Штора зал")

    def test_delays_and_notifications_are_skipped(self):
        sequence = [
            {"delay": {"seconds": 5}},
            {"service": "notify.mobile_app", "data": {"message": "готово"}},
            {"condition": "state", "entity_id": "light.svet_kukhnia"},
            {"service": "light.turn_on", "entity_id": "light.svet_kukhnia"},
        ]
        self.assertEqual(catalog.describe_steps(sequence, name_of), "свет вкл: Свет кухня")

    def test_nested_and_string_steps(self):
        sequence = [
            ["light.turn_on", {"service": "light.turn_off", "entity_id": "light.nochnik_koridor"}],
        ]
        self.assertEqual(catalog.describe_steps(sequence, name_of), "свет вкл; свет выкл: Ночник коридор")

    def test_long_list_is_shortened(self):
        sequence = [
            {
                "service": "light.turn_on",
                "entity_id": ["light.svet_kukhnia", "light.nochnik_koridor", "light.one", "light.two"],
            }
        ]
        self.assertEqual(catalog.describe_steps(sequence, name_of), "свет вкл: Свет кухня, Ночник коридор, one и ещё 1")

    def test_unknown_service_is_ignored(self):
        self.assertEqual(catalog.describe_steps([{"service": "shell_command.echo"}], name_of), "")


class SceneTests(unittest.TestCase):
    def test_targets_grouped_by_domain(self):
        ids = ["light.svet_kukhnia", "light.nochnik_koridor", "cover.shtora_zal"]
        self.assertEqual(
            catalog.describe_targets(ids, name_of),
            "свет: Свет кухня, Ночник коридор; шторы: Штора зал",
        )

    def test_empty_scene(self):
        self.assertEqual(catalog.describe_targets([], name_of), "")


if __name__ == "__main__":
    unittest.main()
