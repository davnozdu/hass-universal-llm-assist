"""Весь путь «Верно?» через настоящий обработчик: счёт, откат и облако.

Дом и состояния — из прогона корпуса (tools/eval): вызовы служб записываются.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import tools.eval.run as harness
from custom_components.universal_llm_assist import intent_agent as agent
from custom_components.universal_llm_assist.learned import LearnedRules
from tools.eval.houses import HOUSES

HOUSE = HOUSES["flat"]


class Talk:
    def __init__(self) -> None:
        self.hass = harness.FakeHass(HOUSE)
        self.learned = LearnedRules()
        self.ents = harness.entities(HOUSE)
        settings = agent.IntentSettings(confirm=True, area_aliases=dict(HOUSE.area_aliases), model_enabled=False)
        with patch.object(agent, "LocalModelClient"):
            self.handler = agent.LocalIntentHandler(self.hass, None, settings, learned=self.learned)

    def say(self, text: str, cid: str = "c1"):
        user_input = SimpleNamespace(text=text, conversation_id=cid, language="ru",
                                     context=SimpleNamespace(id="ctx-" + cid, parent_id=None),
                                     device_id=None, agent_id=None)
        before = len(self.hass.calls)

        async def run():
            with patch.object(agent, "entities_of", return_value=self.ents), \
                    patch.object(agent, "async_call_later", lambda *_a: None):
                return await self.handler.async_handle(user_input)

        result = asyncio.run(run())
        speech = result.response.speech.get("plain", {}).get("speech") if result else None
        return speech, self.hass.calls[before:]

    def rule(self, phrase: str):
        return next((r for r in self.learned._rules.values() if r["phrase"] == phrase), None)


def test_three_confirmations_make_the_rule_active():
    talk = Talk()
    for _ in range(3):
        speech, calls = talk.say("включи торшер")
        assert speech.endswith("Верно?")
        assert calls == [("light", "turn_on", {"entity_id": "light.living_floor"})]
        assert talk.say("верно")[0] == "Хорошо."
    assert talk.rule("включи торшер")["status"] == "active"
    speech, calls = talk.say("включи торшер")
    assert not speech.endswith("Верно?")
    assert calls == [("light", "turn_on", {"entity_id": "light.living_floor"})]
    # Тот же смысл с лишним словом находит то же правило и не спрашивает снова.
    speech, _ = talk.say("включи торшер пожалуйста", "c2")
    assert not speech.endswith("Верно?")


def test_two_confirmations_still_ask():
    talk = Talk()
    for _ in range(2):
        talk.say("выключи торшер")
        talk.say("да")
    assert talk.say("выключи торшер")[0].endswith("Верно?")


def test_no_rolls_back_and_resets_the_count():
    talk = Talk()
    talk.say("выключи свет в спальне")
    talk.say("верно")
    talk.say("выключи свет в спальне")
    speech, calls = talk.say("нет")
    assert speech.startswith("Понял")
    assert calls == [("light", "turn_on", {"entity_id": "light.bedroom_ceiling", "brightness": 128})]
    rule = talk.rule("выключи свет в спальне")
    assert rule["status"] == "watching" and rule["explicit"] == 0


def test_no_dont_turn_it_on_is_a_rollback_not_a_new_ban():
    talk = Talk()
    talk.hass._states["light.kids_night"].state = "off"
    talk.say("включи ночник")
    speech, calls = talk.say("нет, не включай")
    assert speech.startswith("Понял")
    assert calls == [("light", "turn_off", {"entity_id": "light.kids_night"})]


def test_ban_without_a_question_changes_nothing():
    talk = Talk()
    speech, calls = talk.say("не включай свет в спальне")
    assert speech == "Ничего не меняю." and calls == []


def test_yes_with_nothing_to_confirm():
    talk = Talk()
    assert talk.say("верно")[0] == "Сейчас нечего подтверждать."


def test_cloud_answer_is_asked_and_learned():
    talk = Talk()
    user_input = SimpleNamespace(text="сделай уютно в гостиной", conversation_id="cloud", language="ru",
                                 context=SimpleNamespace(id="ctx-cloud", parent_id=None),
                                 device_id=None, agent_id=None)
    before = talk.handler.controllable_states()
    # Облако выключило люстру: состояние сменилось в контексте этой фразы.
    state = talk.hass._states["light.living_ceiling"]
    state.state = "off"
    state.context = SimpleNamespace(id="ctx-cloud", parent_id=None)
    response = SimpleNamespace(speech={"plain": {"speech": "Сделал."}})
    response.async_set_speech = lambda text: response.speech.update(plain={"speech": text})
    result = SimpleNamespace(response=response, continue_conversation=False)

    async def note():
        with patch.object(agent, "entities_of", return_value=talk.ents):
            await talk.handler.async_note_escalation(user_input, before, result)

    asyncio.run(note())
    assert response.speech["plain"]["speech"] == "Сделал. Верно?"
    assert talk.say("верно", "cloud")[0] == "Хорошо."
    rule = talk.rule("сделай уютно в гостиной")
    assert rule is not None and rule["explicit"] == 1
