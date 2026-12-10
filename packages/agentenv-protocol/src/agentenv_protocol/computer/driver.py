"""ComputerDriverEnvironment: a driver writes screen operations, and the base class serves the computer contract
from them: the tools agents call, the framework extensions agentenv calls, the data plane and the card, which lists the
computer's apps as child environments, each reached at ``/svc/<name>/`` through the driver."""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Callable, ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict
from starlette.requests import Request
from starlette.responses import Response
from starlette.websockets import WebSocket

from ..agent_env_environment import (_CARD_CONFIG_ATTR, _TOOL_ATTR, AgentEnvEnvironment, AgentEnvFastMCPApplication,
                                     AgentEnvError, _error_response, _marked_members, add_websocket_route,
                                     control_check, environment_card, read_only_tools)
from ..tool_context import ToolContext
from ..types import EnvironmentCard, EnvironmentExtension, EnvironmentTool
from . import _adb, _linux, annotate, apps, card, svc
from .checks import DEFAULT_PLACEMENT, check_features, check_names
from .dataplane import DEFAULT_DATA_PATHS, DataPlane
from .errors import TargetUnavailable
from .extensions import Extensions
from .operations import PHONE_BUTTONS, ReadyCheck, check_class, default_for
from .platform import Platform, detect
from .recording import Recording
from .runtime import ComputerRuntime
from .prefix import ToolPrefix
from .settings import TOOL_PREFIX_ENV, ComputerSettings, load_settings, tool_prefix_problem
from .tools import COMPUTER_TOOLS, Tools

_log = logging.getLogger(__name__)
#: The caller every call comes from until agents carry an identity of their own.
DEFAULT_IDENTITY = "default"


class DriverPlatform(BaseModel):
    """What a driver serves on one platform its ``supports`` names: the extensions it ``provides``, its ``tools`` and
    its computer/v1 ``features``."""

    model_config = ConfigDict(extra="forbid")

    platform: Platform
    provides: list[str]
    tools: list[str]
    features: dict[str, Any]


class DriverDeclaration(BaseModel):
    """What a ComputerDriverEnvironment class declares, as a ``computer_driver`` env stores it: its card's ``name``, the
    platforms it ``supports``, as predicates, what it serves on each of them, and ``settings``, the JSON schema of its
    ``Settings`` when it adds to the base ones."""

    model_config = ConfigDict(extra="forbid")

    name: str
    supports: list[dict[str, Any]]
    platforms: list[DriverPlatform]
    settings: Optional[dict[str, Any]] = None

    @property
    def placement(self) -> str:
        return next((p.features["placement"] for p in self.platforms if "placement" in p.features), DEFAULT_PLACEMENT)


class ComputerDriverEnvironment(Tools, Extensions, DataPlane, AgentEnvEnvironment):
    """Subclass it and mark the methods that capture and send input (see ``operations``); the class is checked when
    it is defined. Features are class attributes, on the card; ``screenshot_delay_ms``, how long an input's screenshot
    waits, and ``marks_own_inputs`` are class attributes that aren't. A subclass's ``__init__`` calls
    ``super().__init__()``.
    """

    buttons: ClassVar[tuple[str, ...]] = ("left",)
    max_click_count: ClassVar[int] = 1
    #: ``"all"`` for every W3C key, or the key values this computer can press.
    keys: ClassVar[Any] = "all"
    max_text_length: ClassVar[int] = 10_000
    max_wait_ms: ClassVar[int] = 60_000
    max_drag_points: ClassVar[int] = 2
    max_duration_ms: ClassVar[int] = 10_000
    max_key_repeat: ClassVar[int] = 100
    max_scroll_amount: ClassVar[int] = 100
    #: How long after an input ``screenshot: true`` captures, in ms: about the longest this driver's screens take to
    #: show what an input did, as a smooth scroll or the page a key opens; a deploy's ``screenshot_delay_ms`` setting
    #: replaces it.
    screenshot_delay_ms: ClassVar[int] = 500
    #: The driver's own or forwarded tools, by the names it serves them under, that draw their inputs on the
    #: recordings that draw inputs themselves, through ``mark_inputs``; any other that may act is drawn as a chip
    #: naming it.
    marks_own_inputs: ClassVar[frozenset[str]] = frozenset()
    #: The (width, height) modes computer-display/v1 set takes; with ``@set_display`` only.
    display_modes: ClassVar[tuple] = ()
    layouts: ClassVar[tuple[str, ...]] = ("us",)
    #: The platforms the driver supports, as the driver env declares them: ``[{"os": {...}, "arch": [...]}]``.
    supports: ClassVar[list] = []
    #: The settings a deploy gives the driver, read as it starts: ComputerSettings, or a subclass adding its own.
    Settings: ClassVar[type[ComputerSettings]] = ComputerSettings
    #: computer-recording/v1, from ``@record`` if the driver has one, else by polling ``@capture``; ``None`` turns
    #: it off.
    recording: ClassVar[Recording | None] = Recording()
    #: What an agent should know about this driver's computer beyond what its card says, as markdown: the end of its skill.
    notes: ClassVar[str] = ""
    #: What the computer's screen shows, its card's ``screen``: a ``desktop``, a website browser's ``page``, its
    #: active tab, or a phone's ``touch`` screen, whose ``keys`` leave out the buttons ``computer_button`` presses.
    screen_kind: ClassVar[Literal["desktop", "page", "touch"]] = "desktop"
    #: The device's buttons ``computer_button`` presses, from ``PHONE_BUTTONS``; with the phone group only.
    phone_buttons: ClassVar[tuple[str, ...]] = PHONE_BUTTONS
    #: Where the driver runs, on its card: ``inside`` its computer as the session user, or ``beside`` a device it
    #: reaches, such as a phone over adb, whose platform it passes to ``__init__``.
    placement: ClassVar[Literal["inside", "beside"]] = DEFAULT_PLACEMENT
    #: The folders under the session user's home that data/get returns when its caller names none, on the card.
    default_data_paths: ClassVar[tuple[str, ...]] = DEFAULT_DATA_PATHS
    tool_access = True
    #: What the base class keeps for the driver, built by ``__init__``.
    _computer: ComputerRuntime | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        check_names(cls, ComputerDriverEnvironment)
        check_class(cls)
        check_features(cls)

    def __init__(self, settings: ComputerSettings | None = None, platform: Platform | None = None,
                 tool_prefix: str | None = None) -> None:
        self.settings = settings if settings is not None else load_settings(model=type(self).Settings)
        self.platform = platform if platform is not None else detect()
        prefix = os.environ.get(TOOL_PREFIX_ENV, "") if tool_prefix is None else tool_prefix
        if problem := tool_prefix_problem(prefix):
            raise ValueError(problem)
        #: The start of every name it serves a tool under: the deploy's ``AGENTENV_TOOL_PREFIX``, none by default.
        self._computer_prefix = ToolPrefix(prefix)
        self._computer = ComputerRuntime(self)
        #: The routes each app's card opens to agents, by app, read once it answers.
        self._computer_agent_routes: dict[str, list[str]] = {}
        self._computer_redaction = svc.AgentRouteRedaction(self._computer_agent_routes)

    @classmethod
    def declaration(cls, platform: Platform) -> EnvironmentCard:
        """The card this driver class serves on ``platform`` with default settings, under its own name, built without
        running its ``__init__``: what a ``computer_driver`` env records for each platform it supports. The card
        hooks may read the class and the base class's state, not what a subclass's ``__init__`` sets."""
        driver = cls.__new__(cls)
        ComputerDriverEnvironment.__init__(driver, settings=cls.Settings(), platform=platform, tool_prefix="")
        config = dict(getattr(cls, _CARD_CONFIG_ATTR, None) or {})
        card = EnvironmentCard(**{**config, "name": config.get("name") or cls.__name__})
        return AgentEnvFastMCPApplication(card, driver).environment_card

    def on_tool_call(self, context: ToolContext) -> Any:
        """Note that an agent has acted, for the apps whose loads change what's on screen only before one has, and
        draw a call to one of the driver's own or forwarded tools that may act on the recordings that draw inputs,
        since it acts without ``act``, which marks the SDK's: a subclass that has its own calls this one too."""
        apps.note_agent_acted(self._computer.apps)
        if self._computer.recordings.annotating():
            try:
                name = self._computer_prefix.own(context.tool)
                if (name not in COMPUTER_TOOLS and name not in self.marks_own_inputs
                        and self._computer_tool_acts(name)):
                    self._computer.recordings.note([annotate.tool_mark(name, context.arguments, role=context.role,
                                                                       at=datetime.now(timezone.utc))])
            except Exception as e:  # a mark is best effort: the call goes ahead without one
                _log.warning("couldn't mark %s on an annotated recording: %s: %s", context.tool, type(e).__name__, e)
        return None

    def draws_inputs(self) -> bool:
        """Whether a recording now draws inputs: until one does, a tool in ``marks_own_inputs`` has nothing to mark."""
        return self._computer.recordings.annotating()

    async def mark_inputs(self, inputs: Sequence[tuple[str, tuple]]) -> None:
        """Draw what a call to a tool in ``marks_own_inputs`` did on the recordings that draw inputs, in the colour of
        the role that made the call: each input a computer/v1 operation and its arguments as ``act`` takes them, at
        points of the display in its units (``("click", (x, y, button, count, modifiers))``, ``("type_text",
        (text,))``), or ``("tool", (name, arguments))``, a chip naming a tool and its main argument. Best effort, as an
        SDK input's marks are: a mark that can't be made is logged."""
        if not inputs or not self.draws_inputs():
            return
        try:
            role, at = ToolContext.current().role, datetime.now(timezone.utc)
            size = (1, 1)
            if any(operation in annotate.POINTED for operation, _args in inputs):
                display = await self._computer.display_now()
                size = (display.width, display.height)
            marks = []
            for operation, args in inputs:
                marks += ([annotate.tool_mark(*args, role=role, at=at)] if operation == "tool" else
                          annotate.input_marks(operation, args, role=role, at=at, size=size))
            self._computer.recordings.note(marks)
        except Exception as e:
            _log.warning("couldn't mark %s on an annotated recording: %s: %s", [operation for operation, _args in inputs],
                         type(e).__name__, e)

    def _computer_tool_acts(self, name: str) -> bool:
        """Whether the driver's own or forwarded tool ``name``, by the name it is mounted under, may act: its
        annotations don't say it only reads."""
        reading = self.__dict__.get("_computer_reading")
        if reading is None:
            reading = self._computer_reading = read_only_tools(self, self.mounted_card().name)
        return name not in reading

    def has(self, capability: str) -> bool:
        """Whether an operation, or a whole group (``pointer``, ``keyboard``), works on this platform."""
        return self._computer.has(capability)

    def caller_identity(self, context: ToolContext) -> str:
        """Who a call comes from, for each caller's latest frame and others' input since a frame."""
        return DEFAULT_IDENTITY

    async def ready_checks(self) -> list[ReadyCheck]:
        """Checks of the driver's own, run with the base class's by computer-ready/v1; never sends input."""
        return []

    async def bundled_skill(self) -> tuple[str, str, dict[str, str]] | None:
        """The skill the software this driver drives ships for agents, as its description, its SKILL.md body without
        frontmatter, and its other files by relative path; the computer skill leads with it. None by default."""
        return None

    def create_app(self) -> Any:
        self._computer_require_init()
        return self._computer_finish_app(super().create_app())

    def mount(self, app: Any) -> Any:
        self._computer_require_init()
        return self._computer_finish_app(super().mount(app))

    async def children_environments(self) -> list[EnvironmentCard] | None:
        """The computer's apps, from the folders it composed them into."""
        return await apps.children(self._computer.apps) if self._computer.apps else None

    def _computer_finish_app(self, app: Any) -> Any:
        """The app with the computer's apps' routes in front of them; it also logs the screenshot delay, once FastMCP has
        set logging up."""
        _log.info("an input's screenshot is taken %d ms after it", self._computer.effective_screenshot_delay_ms())
        app.custom_route("/svc/{name}/{path:path}", methods=svc.METHODS)(self._computer_forward)
        add_websocket_route(app, "/svc/{name}/{path:path}", self._computer_relay)
        for logger in svc.SERVER_LOGGERS:
            logging.getLogger(logger).addFilter(self._computer_redaction)
        logging.getLogger(svc.FORWARDER_LOGGER).setLevel(logging.WARNING)
        return app

    def _computer_app_folder(self, name: str) -> Optional[Path]:
        return next((folder for folder in self._computer.apps if folder.name == name), None)

    async def _computer_allows(self, folder: Path, connection: Request | WebSocket) -> bool:
        """Whether a call under ``/svc/<name>/`` may go on to the app in ``folder``: with the control token, or on a
        route the app's card says agents reach without it, which the app checks itself. The card is read on the app's
        first call, whoever makes it, since the log's redaction needs its routes too."""
        if folder.name not in self._computer_agent_routes and (card := await apps.served_card(folder)) is not None:
            self._computer_agent_routes[folder.name] = apps.agent_routes(card)
        if control_check()(connection.headers):
            return True
        routes = self._computer_agent_routes.get(folder.name)
        return routes is not None and svc.open_to_agents(routes, svc.target(connection))

    async def _computer_forward(self, request: Request) -> Response:
        """A request under ``/svc/<name>/``, sent on to the app named so: its own server answers it."""
        name = request.path_params["name"]
        if (folder := self._computer_app_folder(name)) is None:
            return _error_response(TargetUnavailable(f"this computer has no app named {name!r}"))
        if not await self._computer_allows(folder, request):
            return _error_response(AgentEnvError(
                "unauthorized", "this route is agent-env's own: it takes the env's control token", status=401))
        answer = await svc.forward(folder, name, request)
        if answer.status_code < 400 and not control_check()(request.headers):
            apps.note_agent_acted(self._computer.apps)
        return answer

    async def _computer_relay(self, websocket: WebSocket) -> None:
        """A WebSocket under ``/svc/<name>/``, relayed both ways to the app named so; refused, before it opens, with no
        such app, or without the control token off the routes the app opens to agents."""
        name = websocket.path_params["name"]
        if (folder := self._computer_app_folder(name)) is None or not await self._computer_allows(folder, websocket):
            await websocket.close(code=1008)
            return
        agent = not control_check()(websocket.headers)
        await svc.relay(folder, name, websocket, (lambda: apps.note_agent_acted(self._computer.apps)) if agent else None)

    # The card: what the driver's operations support.

    def served_tools(self, tools: list[EnvironmentTool]) -> list[EnvironmentTool]:
        return card.served_tools(self, tools)

    def serve_tools_as(self, tools: list[EnvironmentTool]) -> list[EnvironmentTool]:
        return self._computer_prefix.tools(tools)

    def served_instructions(self, text: str) -> str:
        return self._computer_prefix.instructions(text, self._computer_other_tools())

    def _computer_other_tools(self) -> list[str]:
        """Its driver's own and forwarded tools, whose text stays as written, by their own names."""
        return [marker.name for _member, marker in _marked_members(self, _TOOL_ATTR) if marker.name not in COMPUTER_TOOLS] + [
            forwarded.tool.name for forwarded in self.forwarded_tools()]

    def served_extensions(self, extensions: list[EnvironmentExtension]) -> list[EnvironmentExtension]:
        return card.served_extensions(self, extensions)

    def served_operations(self, operations: list[str]) -> list[str]:
        return card.served_operations(self, operations)

    def extension_params(self, uri: str) -> dict:
        return card.extension_params(self, uri)

    def declared_extensions(self) -> list[EnvironmentExtension]:
        return [extension.model_copy(update={"description": self._computer_prefix.text(extension.description)})
                for extension in card.declared_extensions(self)]

    def _computer_require_init(self) -> None:
        if self._computer is None:
            raise TypeError(f"{type(self).__qualname__}.__init__ must call super().__init__()")

    # The defaults for the OS operations on Linux, macOS and Windows, and from beside an Android device.

    @default_for("run_in_session", os=["linux", "macos", "windows"])
    async def _computer_linux_run_in_session(self, argv: list, cwd: str | None, env: dict | None, timeout_s: float):
        return await _linux.run_in_session(argv, cwd, env, timeout_s, output_bytes=self.settings.exec_output_bytes)

    @default_for("write_files", os=["linux", "macos", "windows"])
    async def _computer_linux_write_files(self, files: dict) -> None:
        await asyncio.to_thread(_linux.write_files, files)

    @default_for("run_in_session", os="android")
    async def _computer_android_run_in_session(self, argv: list, cwd: str | None, env: dict | None, timeout_s: float):
        return await _adb.run_in_session(argv, cwd, env, timeout_s, output_bytes=self.settings.exec_output_bytes)

    @default_for("write_files", os="android")
    async def _computer_android_write_files(self, files: dict) -> None:
        await _adb.write_files(files)

    @default_for("read_files", os="android")
    async def _computer_android_read_files(self, paths: list, into: Path) -> None:
        await _adb.read_files(paths, into)


def computer_driver(name: str | None = None, *, supports: list | None = None) -> Callable:
    """Name a driver, its card's name unless ENVIRONMENT_NAME gives one, and declare the platforms it supports."""
    def deco(cls: type) -> type:
        if not (isinstance(cls, type) and issubclass(cls, ComputerDriverEnvironment)):
            raise TypeError("@computer_driver decorates a ComputerDriverEnvironment subclass")
        if supports is not None:
            cls.supports = list(supports)
        return environment_card(name=name)(cls) if name else cls
    return deco
