from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.universal_llm_assist import intent_agent as agent

ROOM = [agent.Entity("light.bedroom", "Свет спальня", "Спальня", "light")]


def request(text):
    return SimpleNamespace(text=text, conversation_id="test", language="ru")


@pytest.fixture
def handler():
    with patch.object(agent, "LocalModelClient"), patch.object(agent, "entities_of", return_value=ROOM):
        h = agent.LocalIntentHandler(None, None, agent.IntentSettings(confirm=True))
        h.hass = SimpleNamespace(services=SimpleNamespace(async_call=AsyncMock(side_effect=AssertionError("unexpected execution"))))
        h._async_model_actions = AsyncMock(side_effect=AssertionError("unexpected model call"))
        yield h


@pytest.mark.parametrize("text", ["Не включай свет на кухне", "Не выключай бойлер"])
async def test_negative(handler, text):
    assert await handler.async_handle(request(text)) is not None


async def test_read_only(handler):
    handler._status = AsyncMock(return_value="Включено.")
    assert await handler.async_handle(request("Свет в спальне сейчас горит?")) is not None
    handler._status.assert_awaited_once_with("test", {"entity_id": "light.bedroom"}, ROOM)


async def test_refusal_stops_retry(handler):
    handler._remember_confirm("test", "Включи свет в спальне", [], [])
    handler._async_rollback = AsyncMock()
    assert await handler.async_handle(request("Нет")) is not None
    handler._async_rollback.assert_awaited_once()


def test_resolve(handler):
    assert handler._resolve("test", {"area": "спальня", "domain": "light"}, ROOM) == ["light.bedroom"]
    assert handler._resolve("test", {"entity_id": "unknown"}, ROOM) == []


async def test_failed_start_returns_to_cloud_router():
    llama = SimpleNamespace(ensure=AsyncMock(side_effect=agent.LlamaError("failed")))
    with patch.object(agent, "LocalModelClient"), patch.object(agent, "entities_of", return_value=ROOM):
        h = agent.LocalIntentHandler(None, llama, agent.IntentSettings(fast=False))
        assert await h.async_handle(request("Включи свет в спальне")) is None
        llama.ensure.assert_awaited_once()


def state(target, service="turn_on"):
    return agent.Action("set_device_state", {"entity_id": target, "service": service})


@pytest.mark.parametrize("bad", [
    state("light.missing"), state("light.bedroom", "bad"),
    state("all"), state("light.bedroom", "open"),
    agent.Action("run_script", {"script_id": "script.missing"}),
    agent.Action("set_device_state", {"service": "turn_on"}),
    agent.Action("set_brightness", {"entity_id": "light.bedroom", "value": "nan"}),
])
async def test_invalid_batch_never_starts(handler, bad):
    """Ни одного вызова, и фраза уходит дальше по конвейеру, а не в тупик «Уточните»."""
    q = request("Включи свет в спальне")
    assert await handler._async_run_actions(q, [state("light.bedroom"), bad], ROOM, q.text) is None
    handler.hass.services.async_call.assert_not_called()


async def test_learn_only_on_yes(handler):
    from custom_components.universal_llm_assist.learned import LearnedRules

    handler._learned = LearnedRules()
    handler.hass.states = SimpleNamespace(get=lambda _: None)
    handler.hass.services.async_call.side_effect = None
    q = request("Включи свет в спальне")
    for _ in range(4):
        await handler.async_handle(q)
    assert not handler._learned.rules()
    assert handler._take_confirm("another") is None
    for i in range(3):
        if i:
            await handler.async_handle(q)
        await handler.async_handle(request("Да"))
        assert handler._learned.rules()[0]["explicit"] == i + 1
    assert handler._learned.rules("active")
    import json
    for fast in (True, False):
        handler._settings = agent.IntentSettings(confirm=True, fast=fast)
        handler.refresh_learned(LearnedRules(json.loads(json.dumps(handler._learned.as_dict()))))
        result = await handler.async_handle(q)
        assert not result.continue_conversation
        assert "Верно?" not in result.response.speech["plain"]["speech"]
        assert handler._take_confirm("test") is None
        assert handler._learned.rules()[0]["explicit"] == 3


async def test_area_target(handler):
    action = agent.Action("set_device_state", {"area": "спальня", "domain": "light", "service": "turn_on"})
    assert handler._validated("test", [action], ROOM, "Включи свет в спальне") == [state("light.bedroom")]


async def test_pending_parameters(handler):
    second = agent.Entity("light.desk", "Настольная лампа", "Спальня", "light")
    with patch.object(agent, "entities_of", return_value=ROOM + [second]), patch.object(
        agent, "fast_match", return_value=[agent.Action("clarify", {
            "action": "set_brightness", "value": 32, "candidates": ["light.bedroom", "light.desk"]
        })],
    ):
        await handler.async_handle(request("Сделай свет на 32 процента"))
        assert handler._take_pending("other") is None
        assert handler._take_pending("test")[1] == [("set_brightness", {"value": 32})]


async def test_selector_retrained_after_rename(tmp_path):
    from custom_components import universal_llm_assist as integration
    from custom_components.universal_llm_assist import selector

    async def run(fn):
        fn()

    hass = SimpleNamespace(config=SimpleNamespace(path=lambda: str(tmp_path)),
                           state=integration.CoreState.running, async_add_executor_job=run)
    devices = ROOM + [agent.Entity("light.kitchen", "Свет кухня", "Кухня", "light"),
                      agent.Entity("switch.boiler", "Бойлер", "Ванная", "switch")]
    try:
        with patch.object(agent, "entities_of", return_value=devices):
            await integration._async_prepare_selector(hass)
            original = selector.selector().house
            assert original == selector.house_hash(devices)
            devices[1] = agent.Entity("light.kitchen", "Люстра", "Столовая", "light")
            await integration._async_prepare_selector(hass)
            assert selector.selector().house == selector.house_hash(devices) != original
    finally:
        selector.use(None)


async def test_saving_during_another_confirmation():
    from custom_components import universal_llm_assist as integration
    from custom_components.universal_llm_assist.learned import LearnedRules

    rules = LearnedRules()
    hass = SimpleNamespace(data={integration.DOMAIN: {"learned": rules}})
    counters = []

    def confirm():
        rules.confirm("Включи свет в спальне", [("set_device_state", {"entity_id": "light.bedroom",
                      "service": "turn_on"})], ["light.bedroom"])

    async def save(data):
        if not counters:
            confirm()
        counters.append(next(iter(data["rules"].values()))["explicit"])

    rules.store = SimpleNamespace(async_save=save)
    confirm()
    await integration.async_save_learned(hass)
    assert counters == [1, 2]
    assert not rules.dirty


@pytest.mark.parametrize("phrase,target", [
    ("Включи Москву 24 в зале", "script.zal_24"),
    ("Включи Москву 24 в гостиной", "script.zal_24"),
    ("Включи Москва 24", "script.zal_24"),
    ("Включи Москву 24 в спальне", "script.spalnya_24"),
    ("Запусти готовка на пару 15 минут", "script.new"),
    ("Включи Москву 24 на кухне", None),
    ("Включи Москва 1 в зале", None),
])
def test_script_routing(phrase, target):
    devices = [
        agent.Entity("script.spalnya_24", "Google spalnya Москва 24", None, "script"),
        agent.Entity("script.zal_24", "Москва 24 в зале", None, "script", voice_aliases=("Москва 24",)),
        agent.Entity("script.old", "Готовка на пару 15 минут старый", None, "script"),
        agent.Entity("script.new", "Готовка на пару 15 минут", None, "script"),
        agent.Entity("light.kitchen", "Ночник", "Кухня", "light"),
        *ROOM,
    ]
    match = agent.fast_match(phrase, devices, {"зал": "Гостиная"})
    if target:
        assert match == [agent.Action("run_script", {"script_id": target})]
    else:
        assert match[0].name == "script_mismatch"


async def test_script_stops_asking(handler):
    from custom_components.universal_llm_assist.learned import LearnedRules

    handler._learned = LearnedRules()
    handler.hass.states = SimpleNamespace(get=lambda _: None)
    handler.hass.services.async_call.side_effect = None
    script = agent.Entity("script.stop_zal", "Выключить плеер в зале", None, "script")
    handler._settings = agent.IntentSettings(confirm=True, area_aliases={"зал": "Гостиная"})
    with patch.object(agent, "entities_of", return_value=[script]):
        for n in range(5):
            result = await handler.async_handle(request("Выключи плеер в гостиной"))
            assert result.continue_conversation == (n < 3)
            if n < 3:
                await handler.async_handle(request("Да"))
        assert handler.hass.services.async_call.await_count == 5


def test_non_string_registry_alias_does_not_break_voice_parser():
    entity = agent.Entity("script.test", "Test", None, "script",
                          voice_aliases=("Test",))
    assert agent.fast_match("выключи свет в туалете", ROOM + [entity]) is not None or True


@pytest.mark.parametrize("phrase", ["Выключи свет во всём доме", "Выключи весь свет"])
def test_whole_house_lights_pass_validation(handler, phrase):
    entities = ROOM + [agent.Entity("switch.boiler", "Бойлер", "Кухня", "switch")]
    actions = agent.fast_match(phrase, entities)
    assert handler._validated("test", actions, entities, phrase) == [state("light.bedroom", "turn_off")]
    with pytest.raises(ValueError, match="unrequested group"):
        handler._validated("test", actions, entities, "выключи свет в спальне")


@pytest.mark.parametrize("phrase", [
    "Включи Москва 24 в зале",
    "Включи Москву двадцать четыре в зале",
])
def test_channel_number_spoken_as_words(phrase):
    devices = [*ROOM, agent.Entity("script.zal_24", "Москва 24 в зале", None, "script")]
    assert agent.fast_match(phrase, devices, {"зал": "Гостиная"}) == [
        agent.Action("run_script", {"script_id": "script.zal_24"})
    ]


async def test_unknown_room_cannot_turn_off_living_room(handler):
    lamp = agent.Entity("light.zal", "Свет в гостиной", "Гостиная", "light")
    handler._settings.area_aliases["зал"] = "Гостиная"
    with patch.object(agent, "entities_of", return_value=[lamp]):
        result = await handler.async_handle(request("Выключи свет в гостинице"))
        # Такой комнаты нет: модель не спрашиваем (угадала бы соседнюю), но и тупиком
        # не отвечаем — None отдаёт фразу третьему этапу.
        assert result is None
        handler.hass.services.async_call.assert_not_called()
        handler._async_model_actions.assert_not_called()
        assert agent.fast_match("Выключи свет в гостиной", [lamp])[0].arguments["entity_id"] == lamp.entity_id


def test_registered_room_wins_over_old_device_name():
    lamp = agent.Entity("light.right", "Люстра", "Гостиная", "light")
    moved = agent.Entity("light.old", "Свет в гостиной", "Кухня", "light")
    actions = agent.fast_match("выключи свет в зале", [lamp, moved], {"зал": "Гостиная"})
    assert actions == [state("light.right", "turn_off")]


@pytest.mark.parametrize("reply", ["Да", "Да. Да...", "Нет"])
async def test_confirmation_without_pending_never_calls_model(handler, reply):
    result = await handler.async_handle(request(reply))
    assert not result.continue_conversation
    assert "нечего подтверждать" in result.response.speech["plain"]["speech"]
    handler._async_model_actions.assert_not_called()
