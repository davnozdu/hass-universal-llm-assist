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
    def test_plain_light_is_lamps_not_extras(self):
        # «Свет в комнате» — обычные лампы комнаты (ночник, ленты и подсветка — нет).
        # Несколько ламп в комнате переключаются вместе: так размечен корпус домов.
        self.assertEqual(ids("выключи свет в зале"), ["light.lamp"])
        self.assertEqual(ids("включи свет в спальне"), ["light.bed_main", "light.bed_second"])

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

    def test_no_strips_in_room_uses_the_only_strip_elsewhere(self):
        # Лент на кухне нет, но лента в доме одна и названа — берём её и говорим, где
        # она стоит. Это правило «прибор в другой комнате», им же размечен корпус.
        actions = fast_path.match("включи ленты на кухне", HOUSE, ALIASES)
        self.assertEqual(actions[0].arguments["entity_id"], "light.strip_a")
        self.assertEqual(actions[0].arguments["found_in"], "Гостиная")

    def test_status_question_is_not_a_command(self):
        actions = fast_path.match("что с ночником на кухне", HOUSE, ALIASES)
        self.assertTrue(not actions or actions[0].name != "set_device_state")


if __name__ == "__main__":
    unittest.main()


class NumberedStripsTest(unittest.TestCase):
    HOUSE2 = [
        Entity("light.kitchen", "Свет кухня", "Кухня", "light"),
        Entity("light.k_strip_1", "Лента кухня 1", "Кухня", "light"),
        Entity("light.k_strip_2", "Лента кухня 2", "Кухня", "light"),
    ]

    def ids(self, phrase):
        actions = fast_path.match(phrase, self.HOUSE2, {})
        if not actions:
            return None
        arguments = actions[0].arguments
        return sorted(arguments.get("entity_ids") or [arguments.get("entity_id")])

    def test_number_picks_the_strip(self):
        for phrase in ("включи ленту 1 на кухне", "включи ленту один на кухне", "включи первую ленту на кухне"):
            self.assertEqual(self.ids(phrase), ["light.k_strip_1"], phrase)
        for phrase in ("включи ленту 2 на кухне", "включи ленту два на кухне", "включи вторую ленту на кухне"):
            self.assertEqual(self.ids(phrase), ["light.k_strip_2"], phrase)

    def test_plural_is_both_and_unnumbered_goes_to_the_model(self):
        self.assertEqual(self.ids("включи ленты на кухне"), ["light.k_strip_1", "light.k_strip_2"])
        self.assertIsNone(self.ids("включи ленту на кухне"))

    def test_spoken_number_equals_digit_in_learned_rules(self):
        from custom_components.universal_llm_assist import learned

        self.assertEqual(learned.similarity("включи ленту 1", "включи ленту один"), 1.0)
        self.assertEqual(learned.similarity("включи ленту 1", "включи ленту два"), 0.0)
