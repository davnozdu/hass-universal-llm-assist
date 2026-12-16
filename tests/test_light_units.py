"""Свет в комнате: весь свет, одна единица, ленты (мн. число), ночник."""

import unittest

from custom_components.universal_llm_assist import fast_path
from custom_components.universal_llm_assist.intents import Entity

HOUSE = [
    Entity("light.lamp", "Свет в зале", "Гостиная", "light"),
    Entity("light.night", "Свет в зале Ночник", "Гостиная", "light"),
    Entity("light.strip_a", "Лента в зале", "Гостиная", "light"),
    Entity("light.strip_b", "TV Backlight зал", "Гостиная", "light"),
    Entity("light.bed_main", "Свет спальня", "Спальня", "light"),
    Entity("light.bed_second", "Светильник спальня", "Спальня", "light"),
    Entity("light.kitchen", "Свет кухня", "Кухня", "light"),
    Entity("light.kitchen_night", "Свет кухня Ночник", "Кухня", "light"),
]
ALIASES = {"зал": "Гостиная"}


def ids(phrase):
    actions = fast_path.match(phrase, HOUSE, ALIASES)
    if not actions:
        return None
    arguments = actions[0].arguments
    return sorted(arguments.get("entity_ids") or [arguments.get("entity_id")])


class LightUnitsTest(unittest.TestCase):
    def test_plain_light_is_one_lamp(self):
        self.assertEqual(ids("выключи свет в зале"), ["light.lamp"])
        self.assertEqual(ids("включи свет в спальне"), ["light.bed_main"])

    def test_whole_light_is_the_whole_group(self):
        self.assertEqual(
            ids("выключи весь свет в зале"),
            ["light.lamp", "light.night", "light.strip_a", "light.strip_b"],
        )

    def test_plural_strips_are_all_strips_and_nothing_else(self):
        self.assertEqual(ids("включи ленты в зале"), ["light.strip_a", "light.strip_b"])
        self.assertEqual(ids("включи все ленты в зале"), ["light.strip_a", "light.strip_b"])

    def test_nightlight_only_when_named(self):
        self.assertEqual(ids("включи ночник на кухне"), ["light.kitchen_night"])
        self.assertEqual(ids("включи свет на кухне"), ["light.kitchen"])

    def test_no_strips_in_room_goes_to_the_model(self):
        self.assertIsNone(ids("включи ленты на кухне"))

    def test_status_question_is_not_a_command(self):
        actions = fast_path.match("что с ночником на кухне", HOUSE, ALIASES)
        self.assertTrue(not actions or actions[0].name != "set_device_state")


if __name__ == "__main__":
    unittest.main()
