"""Страница «Выученные команды»: смотреть, искать и удалять по одной."""

from __future__ import annotations

from pathlib import Path

from aiohttp import web

from homeassistant.components.http import HomeAssistantView
from homeassistant.core import HomeAssistant

PANEL_URL = "/universal_llm_assist/learned"
PANEL_JS = "/api/universal_llm_assist/learned-panel.js"


class LearnedPanelView(HomeAssistantView):
    """Отдаёт скрипт панели из каталога интеграции."""

    url = PANEL_JS
    name = "api:universal_llm_assist:learned_panel"
    requires_auth = False

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass
        self._path = Path(__file__).with_name("www") / "learned-panel.js"

    async def get(self, request: web.Request) -> web.Response:
        try:
            body = self._path.read_text(encoding="utf-8")
        except OSError:
            raise web.HTTPNotFound
        return web.Response(
            text=body,
            content_type="application/javascript",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )


async def async_register_panel(hass: HomeAssistant) -> bool:
    """Пункт в боковом меню: открывается как обычная страница HA."""
    try:
        import homeassistant.components.frontend as frontend
        from homeassistant.components import panel_custom
    except ImportError:
        return False
    if not hass.data.get("frontend_panels"):
        return False
    frontend.async_register_built_in_panel(
        hass,
        component_name="custom",
        sidebar_title="Выученные команды",
        sidebar_icon="mdi:microphone-message",
        frontend_url_path="learned-commands",
        require_admin=True,
        config={
            "_panel_custom": {
                "name": "learned-commands-panel",
                "module_url": PANEL_JS,
                "embed_iframe": False,
            }
        },
    )
    return True
