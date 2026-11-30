"""The checks a driver class passes when it is defined, beside its operations' (``operations.check_class``): its
members leave the base class's own alone, and its features are in range."""
from __future__ import annotations

from pydantic import ValidationError

from ..errors import AgentEnvError
from .dataplane import RELATIVE_PATHS
from .keys import canonical
from .operations import BUTTON_KEYS, GROUPS, PHONE_BUTTONS, declared
from .recording import check_recording
from .settings import MAX_SCREENSHOT_DELAY_MS, ComputerSettings

BUTTONS = ("left", "right", "middle", "back", "forward")
#: Where a driver runs, its card's ``placement``: inside its computer, the default, or beside a device it reaches.
PLACEMENTS = ("inside", "beside")
DEFAULT_PLACEMENT = "inside"
SCREEN_KINDS = ("desktop", "page", "touch")


def placement_problem(placement: object) -> str | None:
    """What is wrong with a driver's placement, as its class or its driver env's env.toml gives it, or None."""
    if placement == "provider":
        return "placement provider, a driver its device's provider serves, isn't supported yet: use inside or beside"
    return None if placement in PLACEMENTS else f"placement is inside or beside, got {placement!r}"


def _touch_problems(cls: type) -> list[str]:
    """What a touch screen's driver gets wrong: a key one of the phone's buttons stands in for, or a mouse, as more
    buttons than a tap or the pointer group, which a finger doesn't have and its skill says it hasn't."""
    problems = []
    button_keys = [key for keys in BUTTON_KEYS.values() for key in keys]
    if cls.keys == "all" or set(cls.keys) & set(button_keys):
        problems.append(f"a touch screen's keys are listed and leave out {', '.join(button_keys)}: "
                        "computer_button presses the device's buttons")
    if tuple(cls.buttons) != ("left",):
        problems.append(f"a touch screen's buttons are ('left',), a tap, got {tuple(cls.buttons)!r}")
    if any(operation in declared(cls) for operation in GROUPS["pointer"]):
        problems.append("a touch screen has no pointer: leave out the pointer group")
    return problems


def check_names(cls: type, base: type) -> None:
    """Refuse a driver member that would replace one of ``base``'s own: its private members and the tools, which
    define the contract. The hooks (``caller_identity``, ``ready_checks``, ...) and the features are the driver's."""
    reserved = {name for name in dir(base)
                if (name.startswith("_") and not name.startswith("__")) or name.startswith("computer_")}
    clash = sorted(name for name in vars(cls) if name in reserved or name.startswith(("_computer_", "computer_")))
    if clash:
        raise TypeError(f"{cls.__qualname__} redefines {', '.join(clash)}, which {base.__name__} uses "
                        "itself; give the driver's own members other names")


def check_features(cls: type) -> None:
    problems = []
    unknown = [b for b in cls.buttons if b not in BUTTONS]
    if "left" not in cls.buttons or unknown:
        problems.append(f"buttons include left and come from {list(BUTTONS)}, got {list(cls.buttons)}")
    for name, low in (("max_click_count", 1), ("max_text_length", 1), ("max_wait_ms", 60_000), ("max_drag_points", 2),
                      ("max_duration_ms", 0), ("max_key_repeat", 1), ("max_scroll_amount", 1)):
        value = getattr(cls, name)
        if not isinstance(value, int) or value < low:
            problems.append(f"{name} is an integer of at least {low}, got {value!r}")
    delay = cls.screenshot_delay_ms
    if not isinstance(delay, int) or not 0 <= delay <= MAX_SCREENSHOT_DELAY_MS:
        problems.append(f"screenshot_delay_ms is an integer from 0 to {MAX_SCREENSHOT_DELAY_MS}, got {delay!r}")
    if cls.keys != "all":
        try:
            if [canonical(k) for k in cls.keys] != list(cls.keys):
                problems.append("keys are W3C key values in their W3C case")
        except AgentEnvError as e:
            problems.append(f"keys: {e.message}")
    if not (isinstance(cls.Settings, type) and issubclass(cls.Settings, ComputerSettings)):
        problems.append(f"Settings is ComputerSettings or a subclass of it, got {cls.Settings!r}")
    if cls.screen_kind not in SCREEN_KINDS:
        problems.append(f"screen_kind is desktop, page or touch, got {cls.screen_kind!r}")
    elif cls.screen_kind == "touch":
        problems += _touch_problems(cls)
    buttons = cls.phone_buttons
    if not (isinstance(buttons, tuple) and buttons and set(buttons) <= set(PHONE_BUTTONS)
            and len(set(buttons)) == len(buttons)):
        problems.append(f"phone_buttons is a tuple of distinct buttons from {list(PHONE_BUTTONS)}, got {buttons!r}")
    if problem := placement_problem(cls.placement):
        problems.append(problem)
    try:
        RELATIVE_PATHS.validate_python(cls.default_data_paths, strict=True)
    except ValidationError:
        problems.append(f"default_data_paths is a tuple of normalized paths relative to the session user's home, got "
                        f"{cls.default_data_paths!r}")
    if ("set_display" in declared(cls)) != bool(cls.display_modes):
        problems.append("display_modes and @set_display come together")
    problems += check_recording(cls.recording)
    if "record" in declared(cls) and cls.recording is None:
        problems.append("@record needs recording, which recording = None turns off")
    if problems:
        raise TypeError(f"{cls.__qualname__}: " + "; ".join(problems))
