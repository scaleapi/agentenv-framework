"""A touch screen with buttons of its own: the phone group is whole or refused, its tools and computer-phone/v1 are
served only where it is declared, computer_button presses only the buttons the card lists, a touch screen's keys leave
the buttons out, and the skill says input is touch with Android's own ways to get around."""
from __future__ import annotations

import pytest

pytest.importorskip("mcp.server.fastmcp")
pytest.importorskip("PIL")

from computer_fake import (  # noqa: E402
    ANDROID,
    FakeDriver,
    MinimalDriver,
    PageFake,
    PhoneFake,
    http_client,
    mcp_session,
)

from agentenv_protocol.computer import TOOL_PREFIX_ENV, ComputerDriverEnvironment, phone_button  # noqa: E402

PHONE = "urn:agentenv:computer-phone/v1"
PHONE_TOOLS = {"computer_button", "computer_open"}


async def _card(driver: ComputerDriverEnvironment) -> tuple[dict, set[str]]:
    async with http_client(driver) as http:
        capabilities = (await http.get("/.well-known/agent-env.json")).json()["capabilities"]
    return {e["uri"]: e for e in capabilities["extensions"]}, {t["name"] for t in capabilities["tools"]}


async def _skill(driver: ComputerDriverEnvironment) -> str:
    async with http_client(driver) as http:
        return (await http.get("/agentenv/ext/skill/get", params={"name": "computer-desktop"})).json()["skill_md"]


def test_half_the_phone_group_is_refused():
    with pytest.raises(TypeError, match="the phone group needs all of @phone_button, @phone_open; missing @phone_open"):
        type("Driver", (MinimalDriver,), {"press_button": phone_button(lambda self, button: None)})


@pytest.mark.parametrize("features, error", [
    ({"keys": "all"}, "a touch screen's keys are listed and leave out Power"),
    ({"keys": ("Enter", "AudioVolumeUp")}, "a touch screen's keys are listed and leave out Power"),
    ({"buttons": ("left", "right")}, r"a touch screen's buttons are \('left',\), a tap, got \('left', 'right'\)"),
    ({"phone_buttons": ()}, "phone_buttons is a tuple of distinct buttons"),
    ({"phone_buttons": ("back", "menu")}, r"phone_buttons is a tuple .*, got \('back', 'menu'\)"),
    ({"phone_buttons": ("back", "back")}, "phone_buttons is a tuple of distinct buttons"),
])
def test_a_touch_screens_features_are_checked_when_the_class_is_defined(features, error):
    with pytest.raises(TypeError, match=error):
        type("Driver", (PhoneFake,), features)


def test_a_touch_screen_with_a_pointer_is_refused():
    with pytest.raises(TypeError, match="a touch screen has no pointer: leave out the pointer group"):
        type("Driver", (FakeDriver,), {"screen_kind": "touch", "keys": ("Enter",), "buttons": ("left",)})


@pytest.mark.asyncio
async def test_a_phone_driver_serves_computer_phone_its_buttons_and_tools_and_other_drivers_none():
    extensions, tools = await _card(PhoneFake())
    assert PHONE_TOOLS <= tools
    assert extensions[PHONE]["params"] == {"phone_buttons": ["back", "home", "recents", "power", "volume_up",
                                                             "volume_down"]}
    assert extensions["urn:agentenv:computer/v1"]["params"]["screen"] == "touch"
    for other in (FakeDriver(), PageFake(), MinimalDriver()):
        extensions, tools = await _card(other)
        assert PHONE not in extensions and not PHONE_TOOLS & tools


@pytest.mark.asyncio
async def test_the_phone_tools_reach_the_driver_and_a_button_the_card_doesnt_list_is_refused():
    class NoPower(PhoneFake):
        phone_buttons = ("back", "home", "recents")

    driver = NoPower()
    async with mcp_session(driver) as session:
        back = await session.call_tool("computer_button", {"button": "back"})
        opened = await session.call_tool("computer_open", {"target": " com.android.settings ", "screenshot": True})
        power = await session.call_tool("computer_button", {"button": "power"})
        blank = await session.call_tool("computer_open", {"target": " "})

    assert driver.screen.log == [("button", "back"), ("open", "com.android.settings")]
    assert back.structuredContent["summary"].startswith("Pressed back")
    assert opened.structuredContent["summary"].startswith("Opened com.android.settings")
    assert "frame" in opened.structuredContent
    assert power.isError and "this phone has no power button; it has back, home, recents" in power.content[0].text
    assert blank.isError and "give an app's package name or label, or a URL" in blank.content[0].text


@pytest.mark.asyncio
async def test_a_phones_skill_says_input_is_touch_names_its_buttons_and_androids_ways_around():
    skill_md = await _skill(PhoneFake())
    input_part = skill_md.partition("## Input")[2].partition("## Shortcuts")[0]
    shortcuts = skill_md.partition("## Shortcuts")[2]
    assert "- Android 13 (amd64), a touch screen." in skill_md and "desktop session" not in skill_md
    assert "look, then tap, swipe and type on what the screen shows." in skill_md
    assert "- Input is touch: `computer_click` taps" in input_part and "Input is foreground" not in skill_md
    assert "- Up to 1 tap in one `computer_click`." in input_part and "- Buttons:" not in input_part
    assert "- The phone's buttons, through `computer_button`: back, home, recents, power, volume_up, volume_down." \
        in input_part
    assert "`back` goes back a screen" in shortcuts and "Swipe down from the top edge" in shortcuts
    assert ("A long press is a `computer_drag` whose two points are the same, with `duration_ms` 600 or more."
            in shortcuts)
    assert "`computer_open` opens an app" in shortcuts and "`['Alt', 'Tab']`" not in skill_md


@pytest.mark.asyncio
async def test_a_phones_shortcuts_name_only_the_tools_and_buttons_it_has():
    class Narrowed(PhoneFake):
        phone_buttons = ("back", "power")

    class Buttonless(MinimalDriver):
        screen_kind = "touch"
        keys = ("Enter",)

        def __init__(self) -> None:
            super().__init__(platform=ANDROID)

    narrowed = (await _skill(Narrowed())).partition("## Shortcuts")[2]
    buttonless = await _skill(Buttonless())
    assert "presses the phone's own buttons: `back` goes back a screen or closes the keyboard." in narrowed
    assert "`home`" not in narrowed and "`recents`" not in narrowed and "`computer_open` opens an app" in narrowed
    assert "computer_button" not in buttonless and "computer_open" not in buttonless
    assert "A long press is a `computer_drag`" in buttonless.partition("## Shortcuts")[2]


@pytest.mark.asyncio
async def test_a_desktop_skill_keeps_its_wording_and_names_no_phone():
    skill_md = await _skill(FakeDriver())
    assert ("- Input is foreground: it goes to the focused window and moves the pointer, as a person's would."
            in skill_md)
    assert "- Buttons: left, right, middle; up to 3 clicks" in skill_md
    assert "look, then click, type and press keys on what the screen shows." in skill_md
    assert "computer_button" not in skill_md and "Input is touch" not in skill_md


@pytest.mark.asyncio
async def test_a_phone_tool_prefix_names_the_phone_tools_as_served(monkeypatch):
    monkeypatch.setenv(TOOL_PREFIX_ENV, "phone_")
    _extensions, tools = await _card(PhoneFake())
    skill_md = await _skill(PhoneFake())
    assert {"phone_computer_button", "phone_computer_open"} <= tools
    assert "`phone_computer_button` presses the phone's own buttons" in skill_md
