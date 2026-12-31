"""The Mistral Vibe agent's modules, imported as its image runs them: by their own names, from its folder and from the
model_relay/ folder its build context takes, whose module the image copies beside the server."""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import agent_env
from tst.util.build_context import sent

AGENT_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "mistral-vibe"
IMPORTED = [str(AGENT_DIR), str(sent(AGENT_DIR, "model_relay/model_relay.py").parent)]
PYTHONPATH = os.pathsep.join(IMPORTED)
sys.path[:0] = IMPORTED
model_relay = importlib.import_module("model_relay")
# By its path: another agent's a2a_server, imported by the same name, may be loaded already.
_spec = importlib.util.spec_from_file_location("mistral_vibe_a2a_server", AGENT_DIR / "a2a_server.py")
a2a_server = importlib.util.module_from_spec(_spec)
# Registered first: pydantic resolves its config's annotations through the module's entry.
sys.modules[_spec.name] = a2a_server
_spec.loader.exec_module(a2a_server)
