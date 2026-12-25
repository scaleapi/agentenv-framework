"""The operations a driver implements, marked with decorators; the base class builds the contract from them.

Each operation is called with screen pixels, positionally, in the order below, and may be sync or async:

    display() -> Display                                  set_display(width, height, scale) -> Display
    capture() -> Image | PIL.Image.Image                  the whole display, at native resolution
    click(x, y, button, count, modifiers) -> Effect | None
    drag(path, button, duration_ms, modifiers) -> Effect | None      path: [(x, y), ...]
    scroll(x, y, direction, amount, modifiers) -> Effect | None
    type_text(text) -> Effect | None                      press(keys) -> Effect | None, one chord
    pointer_move(x, y), pointer_down(button), pointer_up(button), pointer_position() -> (x, y)
    key_down(keys), key_up(keys)
    run_in_session(argv, cwd, env, timeout_s) -> ExecResult            write_files({path: bytes})
    read_files(paths, into)                               copies the files under paths into the local folder into
    record(hints) -> an async iterator of RecordedFrame or RecordedSegment, until it is closed

The page group, for a driver whose screen is a website browser's active tab:

    navigate(url)                                         history(direction), back, forward or reload
    tabs(action, tab, url) -> [Tab, ...]                  list, open, switch or close; the tabs open after it
    dialog(accept, text)                                  upload(paths), relative to the session user's ~/Uploads
    page_state() -> PageState

The phone group, for a driver whose screen is a phone's touch screen:

    phone_button(button)                                  one of PHONE_BUTTONS, as the device's own button does
    phone_open(target)                                    an installed app, by package, or a URL

A page driver's ``capture`` may return its ``Image`` with the ``page`` it shows, read with it, which every frame then
carries rather than one ``page_state`` reads after.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

from .platform import Platform, matches, normalize, overlap

REQUIRED = ("display", "capture", "click", "drag", "scroll", "type_text", "press")
GROUPS = {
    "pointer": ("pointer_move", "pointer_down", "pointer_up", "pointer_position"),
    "keyboard": ("key_down", "key_up"),
    "page": ("navigate", "history", "tabs", "dialog", "upload", "page_state"),
    "phone": ("phone_button", "phone_open"),
}
#: The phone's own buttons, which are not keys: ``computer_button`` presses them.
PHONE_BUTTONS = ("back", "home", "recents", "power", "volume_up", "volume_down")
#: The W3C keys a touch screen's ``keys`` leave out, by the phone button that does their work, so each thing has one
#: way; mute goes with ``volume_down``, which turns the sound down to nothing.
BUTTON_KEYS = {"power": ("Power", "PowerOff"), "volume_up": ("AudioVolumeUp",),
               "volume_down": ("AudioVolumeDown", "AudioVolumeMute")}
OPTIONAL = ("set_display", "run_in_session", "write_files", "read_files", "record")
INPUT = frozenset({"click", "drag", "scroll", "type_text", "press", "pointer_move", "pointer_down", "pointer_up",
                   "key_down", "key_up", "navigate", "history", "tabs", "dialog", "upload", "phone_button",
                   "phone_open"})
#: The input a page's open dialog blocks, which is refused while one is open there.
DIALOG_BLOCKS = INPUT - {"tabs", "dialog", "upload"}

_OP_ATTR = "_aec_operation"


@dataclass(frozen=True)
class Display:
    """The display: its resolution in screen pixels, how many image pixels a capture has per screen pixel, and, for a
    screen that turns, the quarter turns it is turned from its natural way up (a half turn keeps its size)."""
    width: int
    height: int
    scale: float = 1.0
    turns: int = 0


@dataclass(frozen=True)
class Image:
    """A capture: encoded ``png`` or ``jpeg`` bytes, or raw pixels in a Pillow raw mode (``RGB``, ``RGBA``, ``BGRA``,
    ``BGRX``); and, from a page driver, the page it shows."""
    width: int
    height: int
    data: bytes
    mode: str = "png"
    page: PageState | None = None


@dataclass(frozen=True)
class Effect:
    """What a driver can confirm an input did; unknown fields stay None."""
    focus_changed: bool | None = None
    pointer_moved: bool | None = None
    clipboard_used: bool | None = None
    detail: str | None = None


@dataclass(frozen=True)
class Tab:
    """A tab of a website browser: its id, the browser's own, its page's URL and title, and the label of the lease
    it's in, None for the browser's default context."""
    id: str
    url: str
    title: str
    active: bool = False
    context: str | None = None


@dataclass(frozen=True)
class PageDialog:
    """A JavaScript dialog open on a page: ``alert``, ``confirm``, ``prompt`` or ``beforeunload``."""
    type: str
    message: str
    default_text: str = ""


@dataclass(frozen=True)
class FileChooser:
    """A file chooser a page opened, waiting for files: several, or one."""
    multiple: bool = False


@dataclass(frozen=True)
class PageState:
    """The page a page driver's screen shows: the active tab's id, URL and title, the dialog open on it, and the file
    chooser it opened that waits."""
    tab: str
    url: str
    title: str
    dialog: PageDialog | None = None
    file_chooser: FileChooser | None = None


@dataclass(frozen=True)
class ExecResult:
    exit_code: int | None
    stdout: bytes = b""
    stderr: bytes = b""
    timed_out: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class ReadyCheck:
    name: str
    ok: bool
    detail: str = ""
    #: Failed for good: the check can't pass again, so the computer has failed.
    final: bool = False


@dataclass(frozen=True)
class _Mark:
    operation: str
    predicates: dict
    default: bool = False


def _marker(operation: str) -> Callable:
    def decorate(fn: Callable | None = None, /, **predicates: Any) -> Callable:
        mark = _Mark(operation, normalize(predicates))

        def deco(f: Callable) -> Callable:
            setattr(f, _OP_ATTR, mark)
            return f

        return deco(fn) if fn is not None else deco

    decorate.__name__ = decorate.__qualname__ = operation
    decorate.__doc__ = (f"Mark the method that performs ``{operation}``. Use bare, or with predicates "
                        f"(os, distribution, version, arch, display) to choose it per platform.")
    return decorate


display = _marker("display")
set_display = _marker("set_display")
capture = _marker("capture")
click = _marker("click")
drag = _marker("drag")
scroll = _marker("scroll")
type_text = _marker("type_text")
press = _marker("press")
pointer_move = _marker("pointer_move")
pointer_down = _marker("pointer_down")
pointer_up = _marker("pointer_up")
pointer_position = _marker("pointer_position")
key_down = _marker("key_down")
key_up = _marker("key_up")
navigate = _marker("navigate")
history = _marker("history")
tabs = _marker("tabs")
dialog = _marker("dialog")
upload = _marker("upload")
page_state = _marker("page_state")
phone_button = _marker("phone_button")
phone_open = _marker("phone_open")
run_in_session = _marker("run_in_session")
write_files = _marker("write_files")
read_files = _marker("read_files")
record = _marker("record")


def default_for(operation: str, **predicates: Any) -> Callable:
    """Mark one of the base class's per-OS defaults, which a driver's own method for the operation replaces."""
    def deco(f: Callable) -> Callable:
        setattr(f, _OP_ATTR, _Mark(operation, normalize(predicates), default=True))
        return f
    return deco


def declared(cls: type) -> dict[str, list[tuple[str, dict]]]:
    """Every operation the class marks, as (method name, predicates), with the base class's defaults dropped for
    an operation the driver implements itself."""
    found: dict[str, list[tuple[str, _Mark]]] = {}
    for name in dir(cls):
        if name.startswith("__"):
            continue
        mark = getattr(inspect.getattr_static(cls, name, None), _OP_ATTR, None)
        if isinstance(mark, _Mark):
            found.setdefault(mark.operation, []).append((name, mark))
    out = {}
    for operation, marks in found.items():
        own = [(name, mark) for name, mark in marks if not mark.default]
        out[operation] = [(name, mark.predicates) for name, mark in (own or marks)]
    return out


def check_class(cls: type) -> None:
    """The class-definition checks: every required operation, whole groups, one method per operation per
    platform. Raises TypeError naming what is wrong."""
    ops = declared(cls)
    problems = []
    missing = [op for op in REQUIRED if op not in ops]
    if missing:
        problems.append(f"missing required operation(s): {', '.join('@' + op for op in missing)}")
    for group, members in GROUPS.items():
        have = [op for op in members if op in ops]
        if have and len(have) != len(members):
            lacking = [op for op in members if op not in ops]
            problems.append(f"the {group} group needs all of {', '.join('@' + op for op in members)}; "
                            f"missing {', '.join('@' + op for op in lacking)}")
    for op, methods in ops.items():
        for i, (a, pa) in enumerate(methods):
            for b, pb in methods[i + 1:]:
                if overlap(pa, pb):
                    problems.append(f"@{op} is marked on both {a} and {b}, and some platform matches both")
    if problems:
        raise TypeError(f"{cls.__qualname__}: " + "; ".join(problems))


def resolve(cls: type, running: Platform) -> dict[str, str]:
    """The method each operation uses on ``running``, by name. A required operation with no method for it raises
    RuntimeError; a group is kept only when all of it matches."""
    chosen = {}
    for op, methods in declared(cls).items():
        hits = [name for name, predicates in methods if matches(predicates, running)]
        if hits:
            chosen[op] = hits[0]
    missing = [op for op in REQUIRED if op not in chosen]
    if missing:
        raise RuntimeError(f"{cls.__qualname__} has no method for {', '.join('@' + op for op in missing)} "
                           f"on this platform ({running.as_dict()})")
    for members in GROUPS.values():
        if not all(op in chosen for op in members):
            for op in members:
                chosen.pop(op, None)
    return chosen
