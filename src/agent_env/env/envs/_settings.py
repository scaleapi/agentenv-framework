from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agent_env.config import ENV_REF_PREFIX, SECRET_REF_PREFIX, get_config, is_bare_reference

_SETTING_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def settings_problems(settings: Any, secret_settings: list[str]) -> list[str]:
    """Why ``settings`` can't be what a server is handed; no problem repeats a secret's value."""
    if not isinstance(settings, dict):
        return [f"settings is a table of a setting's value by its name, not a {type(settings).__name__}"]
    problems = []
    for name, value in settings.items():
        if not isinstance(name, str) or not _SETTING_NAME.fullmatch(name):
            problems.append(f"settings: {name!r} isn't a setting's name")
        elif name in secret_settings:
            if not is_bare_reference(value):
                problems.append(f"settings.{name} is a secret, so it's a {SECRET_REF_PREFIX}KEY or {ENV_REF_PREFIX}NAME "
                                "reference with no ?default, never its value")
        elif not isinstance(value, (str, int, float, bool)):
            problems.append(f"settings.{name} is a string, number or boolean, not {value!r}")
    return problems


def settings_environment(settings: Mapping[str, Any]) -> dict[str, str]:
    resolved = {name: get_config().resolve_reference(value) for name, value in settings.items()}
    get_config().refuse_kept_model_key(resolved.values(), "An environment's settings")
    return {name: value if isinstance(value, str) else json.dumps(value) for name, value in resolved.items()}
