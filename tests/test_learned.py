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


LIGHT = ["light.zal", "sensor.spalnia_humidity", "light.tasmota", "sensor.zal_temperature"]
WRONG = [("get_device_status", {"entity_id": "light.tasmota"})]
RIGHT = [("get_device_status", {"entity_id": "sensor.spalnia_humidity"})]


def test_implausible_answer_is_not_learned():
    """«влажно ли в спальне» → лента в спальне: модель ошиблась, учить нельзя."""
    rules = learned.LearnedRules()
    for _ in range(learned.THRESHOLD + 2):
        assert rules.record("влажно ли сейчас в спальне", WRONG, LIGHT) is None
    assert rules.rules() == []


def test_matching_sensor_is_learned():
    rules = learned.LearnedRules()
    status = None
    for _ in range(learned.THRESHOLD):
        status = rules.record("сыро ли сейчас в спальне", RIGHT, LIGHT)
    assert status == "active"
    assert rules.lookup("сыро ли сейчас в спальне", LIGHT) == RIGHT


def test_light_phrase_wants_light():
    rules = learned.LearnedRules()
    light_on = [("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
    sensor = [("get_device_status", {"entity_id": "sensor.zal_temperature"})]
    for _ in range(learned.THRESHOLD):
        rules.record("включи свет в зале", light_on, LIGHT)
    assert rules.rules()[0]["status"] == "pending"
    assert rules.record("включи свет в зале", sensor, LIGHT) is None


def test_temperature_phrase_rejects_light():
    rules = learned.LearnedRules()
    for _ in range(learned.THRESHOLD):
        assert rules.record("какая температура в зале", WRONG, LIGHT) is None


def test_dry_word_rejects_light_too():
    rules = learned.LearnedRules()
    for _ in range(learned.THRESHOLD):
        assert rules.record("насколько сухо в спальне", WRONG, LIGHT) is None
    assert rules.rules() == []


def test_duplicates_are_dropped():
    rules = learned.LearnedRules()
    turn_on = [("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
    for phrase in (
        "включи свет в зале",
        "включи, пожалуйста, свет в зале",
        "включи свет в спальне",
    ):
        for _ in range(learned.THRESHOLD):
            rules.record(phrase, turn_on, LIGHT)
    assert rules.drop_duplicates() == 1
    assert sorted(item["phrase"] for item in rules.rules()) == [
        "включи свет в зале",
        "включи свет в спальне",
    ]


def test_different_actions_are_not_duplicates():
    rules = learned.LearnedRules()
    on = [("set_device_state", {"entity_id": "light.zal", "service": "turn_on"})]
    off = [("set_device_state", {"entity_id": "light.zal", "service": "turn_off"})]
    for _ in range(learned.THRESHOLD):
        rules.record("включи свет в зале", on, LIGHT)
        rules.record("выключи свет в зале", off, LIGHT)
    assert rules.drop_duplicates() == 0
    assert len(rules.rules()) == 2


# --- одна команда разными словами ------------------------------------------


def test_similarity_accepts_asr_slips():
    # «Ключи ленту в зале» — тот же смысл: начала слова не хватило.
    assert learned.similarity("включи ленту в зале", "ключи ленту в зале") >= 0.5
    # «Туалеге» вместо «туалете» — окончание/опечатка.
    assert learned.similarity("выключи свет в туалете", "выключи свет в туалеге") >= 0.5
    assert learned.similarity("выключи свет в ванной", "выключи свет в ванне") >= 0.5


def test_similarity_does_not_merge_other_rooms_or_devices():
    assert learned.similarity("включи ленту в зале", "включи ленту в спальне") == 0.0
    assert learned.similarity("включи свет в зале", "включи ленту в зале") == 0.0
    assert learned.similarity("включи свет в зале", "выключи свет в зале") == 0.0


def test_variant_counts_toward_the_same_rule():
    rules = learned.LearnedRules()
    for _ in range(2):
        rules.confirm("включи ленту в зале", TURN_ON, ENTITIES)
    # Третье подтверждение пришло кривым распознаванием — счётчик тот же.
    assert rules.confirm("ключи ленту в зале", TURN_ON, ENTITIES) == "active"
    assert [item["phrase"] for item in rules.rules(status="active")] == ["включи ленту в зале"]
    assert len(rules.rules()) == 1


def test_variant_lookup_finds_active_rule():
    rules = learned.LearnedRules()
    for _ in range(3):
        rules.confirm("включи ленту в зале", TURN_ON, ENTITIES)
    assert rules.lookup("ключи ленту в зале", ENTITIES) == TURN_ON


def _rule(phrase, count, status):
    return {
        "phrase": phrase,
        "actions": [[name, dict(arguments)] for name, arguments in TURN_ON],
        "signature": learned.actions_key(TURN_ON),
        "count": count,
        "status": status,
        "first_seen": 1.0,
        "last_seen": 2.0,
    }


def test_duplicates_merge_counts_and_status():
    # Так выглядел кэш после недели распознавания: одна команда разными словами.
    rules = learned.LearnedRules({
        "включи ленту в зале": _rule("включи ленту в зале", 3, "active"),
        "ключи ленту в зале": _rule("ключи ленту в зале", 1, "watching"),
    })
    assert rules.drop_duplicates() == 1
    left = rules.rules()
    assert len(left) == 1
    assert left[0]["status"] == "active"
    assert left[0]["count"] == 4


def test_duplicates_do_not_merge_other_rooms():
    rules = learned.LearnedRules({
        "включи ленту в зале": _rule("включи ленту в зале", 3, "active"),
        "включи ленту в спальне": _rule("включи ленту в спальне", 1, "watching"),
    })
    assert rules.drop_duplicates() == 0
    assert len(rules.rules()) == 2


def test_duplicates_with_entity_list_do_not_crash():
    # «Свет в туалете и ванной» хранит entity_ids списком — ключ должен строиться.
    pair = [("set_device_state", {"entity_ids": ["light.a", "light.b"], "service": "turn_on"})]
    rules = learned.LearnedRules({
        "включи свет в туалете и ванной": {
            "phrase": "включи свет в туалете и ванной",
            "actions": [[name, dict(arg)] for name, arg in pair],
            "signature": learned.actions_key(pair),
            "count": 2,
            "status": "watching",
            "first_seen": 1.0,
            "last_seen": 2.0,
        },
        "включи свет в туалете и в ванной": {
            "phrase": "включи свет в туалете и в ванной",
            "actions": [[name, dict(arg)] for name, arg in pair],
            "signature": learned.actions_key(pair),
            "count": 1,
            "status": "watching",
            "first_seen": 1.0,
            "last_seen": 2.0,
        },
    })
    assert rules.drop_duplicates() == 1
    assert len(rules.rules()) == 1


def test_silence_history_never_counts_as_three_yes():
    rules = learned.LearnedRules()
    phrase = "включи свет в зале"
    repeat(rules, phrase, TURN_ON, 5)
    rules.confirm(phrase, TURN_ON, ENTITIES)
    assert not rules.lookup(phrase, ENTITIES)
    rules.confirm(phrase, TURN_ON, ENTITIES)
    rules.confirm(phrase, TURN_ON, ENTITIES)
    assert rules.lookup(phrase, ENTITIES)
    assert rules.replace(phrase, TURN_ON, active=False)
    assert not rules.lookup(phrase, ENTITIES)
    rules.confirm(phrase, TURN_ON, ENTITIES)
    assert not rules.lookup(phrase, ENTITIES)


def test_group_with_missing_target_cannot_be_learned():
    rules = learned.LearnedRules()
    group = [("set_device_state", {"entity_ids": ["light.zal", "light.missing"], "service": "turn_on"})]
    for _ in range(3):
        rules.confirm("включи свет в двух комнатах", group, ENTITIES)
    assert not rules.rules()


def test_numeric_and_negative_variants_are_distinct():
    assert not learned.similarity("включи свет в зале", "не включи свет в зале")
    assert not learned.similarity("свет на кухне на 30 процентов", "свет на кухне на 80 процентов")
