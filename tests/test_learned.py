"""Самообучение: выученная фраза не должна ни молчать, ни срабатывать вслепую."""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    path = ROOT / "custom_components" / "universal_llm_assist" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


learned = _load("learned", "learned.py")

ENTITIES = ["light.zal", "light.spalnia", "script.movie"]
TURN_ON = [("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
STATUS = [("get_device_status", {"entity_id": "light.zal"})]


def repeat(rules, phrase, actions, times):
    last = None
    for _ in range(times):
        last = rules.record(phrase, actions, ENTITIES)
    return last


def test_phrase_key_ignores_noise():
    assert learned.phrase_key("Выключи, СВЕТ!") == learned.phrase_key("выключи свет")
    assert learned.phrase_key("ёлка свет") == learned.phrase_key("елка свет")


def test_watching_before_threshold():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD - 1)
    assert rules.rules(status="active") == []
    assert rules.rules(status="pending") == []
    assert rules.lookup("включи свет в зале", ENTITIES) is None


def test_read_only_activates_by_itself():
    rules = learned.LearnedRules()
    status = repeat(rules, "горит ли свет в зале", STATUS, learned.THRESHOLD)
    assert status == "active"
    assert rules.lookup("горит ли свет в зале", ENTITIES) == STATUS


def test_mutating_waits_for_approval():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD + 5)
    assert rules.lookup("включи свет в зале", ENTITIES) is None
    assert [item["status"] for item in rules.rules(status="pending")] == ["pending"]
    assert rules.approve("включи свет в зале") is True
    assert rules.lookup("включи свет в зале", ENTITIES) == TURN_ON


def test_other_answers_reset_the_counter():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет", TURN_ON, learned.THRESHOLD - 1)
    rules.record("включи свет", STATUS, ENTITIES)
    assert rules.rules()[0]["count"] == 1
    repeat(rules, "включи свет", TURN_ON, learned.THRESHOLD - 1)
    assert rules.rules(status="active") == []
    assert rules.rules(status="pending") == []


def test_unknown_entity_is_not_learned():
    rules = learned.LearnedRules()
    ghost = [("set_device_state", {"entity_id": "light.gone", "service": "turn_on"})]
    assert repeat(rules, "включи свет в подвале", ghost, learned.THRESHOLD) is None
    assert rules.rules() == []


def test_learned_rule_of_missing_entity_is_ignored():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD)
    rules.approve("включи свет в зале")
    assert rules.lookup("включи свет в зале", ["light.spalnia"]) is None


def test_one_word_phrase_is_not_learned():
    rules = learned.LearnedRules()
    repeat(rules, "свет", TURN_ON, learned.THRESHOLD)
    assert rules.rules() == []


def test_forget_removes_rule():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD)
    assert rules.forget("включи свет в зале") is True
    assert rules.rules() == []
    assert rules.forget("включи свет в зале") is False


def test_clear_and_drop_invalid():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD)
    repeat(rules, "горит ли свет в зале", STATUS, learned.THRESHOLD)
    assert rules.drop_invalid(["light.zal"]) == 0
    assert rules.drop_invalid(["light.spalnia"]) == 2
    assert rules.rules() == []
    assert rules.clear() == 0


def test_replace_fixes_a_wrong_rule():
    rules = learned.LearnedRules()
    repeat(rules, "включи свет в зале", TURN_ON, learned.THRESHOLD)
    rules.approve("включи свет в зале")
    better = [("set_device_state", {"entity_id": "light.zal", "service": "toggle"})]
    assert rules.replace("включи свет в зале", better, active=False) is True
    assert rules.lookup("включи свет в зале", ENTITIES) is None
    assert rules.rules()[0]["status"] == "pending"
    rules.approve("включи свет в зале")
    assert rules.lookup("включи свет в зале", ENTITIES) == better
