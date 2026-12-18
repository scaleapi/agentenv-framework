"""The computer skill: a SKILL.md an agent reads before it uses the computer, written from the computer as it booted:
its platform, its session user, its screen, its OS's shortcuts, what its card declares, and the driver's notes. A
driver whose software ships a skill of its own (``bundled_skill``) leads with it, its files beside the SKILL.md, and
the computer's part follows. It says nothing about any task."""
from __future__ import annotations

import getpass
import os
from pathlib import Path
from typing import TYPE_CHECKING

from . import _adb
from .keys import PRINTABLE_KEYS
from .platform import entry_for, platform_key

if TYPE_CHECKING:
    from .driver import ComputerDriverEnvironment

#: The chords Linux apps keep for editing, whatever their desktop.
_LINUX_APPS = """\
- Copy, cut and paste: `['Control', 'c']`, `['Control', 'x']`, `['Control', 'v']`; in a terminal, with `'Shift'` too.
- Undo `['Control', 'z']`, save `['Control', 's']`, select all `['Control', 'a']`, find `['Control', 'f']`.
"""
#: How each platform does the everyday actions, its chords as ``computer_key`` takes them, by platform key: a
#: distribution's replace its OS type's.
SHORTCUTS = {
    "linux": _LINUX_APPS + """\
- Switch windows `['Alt', 'Tab']`; close the focused one `['Alt', 'F4']`.
- In a file manager, `['Control', 'l']` takes a typed path, `['F2']` renames and `['Control', 'Shift', 'n']` makes a
  folder.
""",
    "linux/omarchy": """\
- Workspaces: `['Super', '1']` to `['Super', '9']` switch to one; `['Super', 'Shift', '1']` to `['Super', 'Shift', '9']`
  move the focused window there.
- Windows tile side by side. `['Super', 'ArrowLeft']` and the other arrows focus the window that way, and with
  `'Shift'` too move it there; `['Super', 'w']` closes the focused window, `['Super', 'f']` makes it full screen and
  `['Super', 't']` floats or tiles it.
- `['Super', 'Enter']` opens a terminal, `['Super', 'Shift', 'f']` the file manager and `['Super', 'Shift', 'b']` the
  browser; `['Super', 'Alt', ' ']` the app launcher, where a typed name and Enter start an app; `['Super', ' ']`
  Omarchy's menu; `['Super', 'k']` the list of every shortcut.
""" + _LINUX_APPS + """\
- `['Super', 'c']`, `['Super', 'x']` and `['Super', 'v']` copy, cut and paste in any window, a terminal too.
""",
    "android": """\
- Swipe down from the top edge, a `computer_drag` from the top row down, for the notifications and quick settings;
  on the home screen, swipe up for every app.
- A long press is a `computer_drag` whose two points are the same, with `duration_ms` 600 or more.
""",
}
#: What each of the phone's buttons does, for the shortcuts of a driver that presses it.
_PHONE_BUTTON_USES = {"back": "`back` goes back a screen or closes the keyboard",
                      "home": "`home` shows the home screen", "recents": "`recents` the apps open lately"}
_SESSIONS = {"x11": "an X11 session", "wayland": "a Wayland session"}
#: Who the agent acts as, and its home, by OS type, where the base class's OS defaults reach the device from beside it
#: rather than run as the driver's own user: on Android, adb's shell user under shared storage.
_ACCOUNTS = {"android": (_adb.USER, _adb.HOME)}


async def skill(driver: ComputerDriverEnvironment) -> tuple[str, str, dict[str, str]]:
    """The skill's description, its markdown body and its other files, as ``agent_skill`` takes them."""
    display = await driver._computer.display_now()
    platform = driver.platform
    system = " ".join(part for part in ((platform.distribution or platform.os or "").title(), platform.version,
                                        f"({platform.arch})" if platform.arch else None) if part)
    touch = driver.screen_kind == "touch"
    if touch:
        session = "a touch screen"
    else:
        session = _SESSIONS.get(platform.display or "", "a desktop session")
        if desktop := os.environ.get("XDG_CURRENT_DESKTOP"):
            session += f" ({desktop})"
    acting = "tap, swipe and type" if touch else "click, type and press keys"
    user, home = _ACCOUNTS.get(platform.os or "") or (getpass.getuser(), Path.home())
    description = (f"How to use this computer through its computer_* tools: {system}, {display.width}x{display.height}, "
                   "what its input takes, and its shortcuts.")
    bundled = await driver.bundled_skill()
    opening = ([
        "# Using this computer",
        "You see this computer through `computer_screenshot` and drive it through the other `computer_*` tools, as a "
        f"person at its screen would: look, then {acting} on what the screen shows.",
    ] if bundled is None else [
        "# This computer",
        "Beside the tools above, this computer serves its `computer_*` tools: `computer_screenshot` shows the screen, "
        f"and the others {acting} on what it shows.",
    ])
    sections = [
        *opening,
        "## The computer",
        "\n".join([f"- {system}, {session}.", f"- You act as `{user}`, whose home is `{home}`.",
                   f"- The screen is {display.width}x{display.height}."]),
        "## Input",
        _input(driver),
    ]
    shortcuts = entry_for(SHORTCUTS, platform_key(platform.os, platform.distribution)) or ""
    shortcuts += _phone_shortcuts(driver)
    if shortcuts:
        sections += ["## Shortcuts", shortcuts.rstrip()]
    if notes := driver.notes.strip():
        sections += ["## Notes", notes]
    body = "\n\n".join(sections) + "\n"
    prefix = driver._computer_prefix
    lead = f"{rule}\n\n" if (rule := prefix.rule(driver._computer_other_tools())) else ""
    if bundled is None:
        return prefix.text(description), prefix.text(lead + body), {}
    own_description, own_body, files = bundled
    return (prefix.text(f"{own_description} This computer: {system}, {display.width}x{display.height}, and its "
                        "computer_* tools."),
            prefix.text(lead + own_body.rstrip() + "\n\n" + body), files)


def _input(driver: ComputerDriverEnvironment) -> str:
    keys = ("any W3C key name, such as `'Enter'`, `'Control'`, `'ArrowLeft'` or `'a'`" if driver.keys == "all" else
            _keys(driver.keys))
    space, scale = driver.settings.default_space, driver.settings.default_norm_scale
    points = ("pixels of the latest screenshot" if space == "frame" else
              f"0 to {scale} across and down the latest screenshot")
    lines = [
        _clicks(driver),
        f"- Keys: {keys}. A chord is pressed in order and released in reverse.",
        f"- Up to {driver.max_text_length} characters in one `computer_type`; `computer_wait` waits up to "
        f"{driver.max_wait_ms} ms.",
        f"- Points are {points}, unless a call names another space.",
        _delivery(driver),
    ]
    if driver.has("phone"):
        lines.append(f"- The phone's buttons, through `computer_button`: {', '.join(driver.phone_buttons)}.")
    return "\n".join(lines)


def _clicks(driver: ComputerDriverEnvironment) -> str:
    """What one ``computer_click`` takes: taps on a touch screen, else presses of the mouse buttons it has."""
    if driver.screen_kind == "touch":
        taps = "1 tap" if driver.max_click_count == 1 else f"{driver.max_click_count} taps"
        return f"- Up to {taps} in one `computer_click`."
    return f"- Buttons: {', '.join(driver.buttons)}; up to {driver.max_click_count} clicks in one `computer_click`."


def _delivery(driver: ComputerDriverEnvironment) -> str:
    """How input reaches the screen: as a finger's on a touch screen, else to the focused window with the pointer."""
    if driver.screen_kind == "touch":
        return ("- Input is touch: `computer_click` taps, `computer_drag` swipes and `computer_scroll` scrolls under "
                "its point, as a person's finger would; there is no pointer.")
    return "- Input is foreground: it goes to the focused window and moves the pointer, as a person's would."


def _phone_shortcuts(driver: ComputerDriverEnvironment) -> str:
    """The ways around a phone through the phone group's tools, naming only the buttons the driver presses."""
    if not driver.has("phone"):
        return ""
    uses = [use for button, use in _PHONE_BUTTON_USES.items() if button in driver.phone_buttons]
    lines = [f"- `computer_button` presses the phone's own buttons: {', '.join(uses)}.\n"] if uses else []
    return "".join(lines) + ("- `computer_open` opens an app by its package name or the label under its icon, or a "
                             "link in the app that handles it.\n")


def _keys(keys) -> str:
    """The keys a driver takes, every printable ASCII character said once when it takes them all."""
    every = set(PRINTABLE_KEYS) <= set(keys)
    named = [key for key in keys if not (every and key in PRINTABLE_KEYS)]
    return "only " + ", ".join(f"`{key!r}`" for key in named) + (", and any printable ASCII character" if every else "")
