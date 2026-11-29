"""Write an agent's ATIF fixtures (``tst/data/<agent>_atif``, its name's dashes as underscores) from what ``record.py``
recorded: one file per scenario, a context's turns, each its atif/1 final read's turn context and aux log, its native
final read's events (none for a turn that failed before it had any) and the usage the turn reported. An aux record its
spec's ``unshipped`` names (by aux file, the kinds its ``payload.event.kind`` gives) is left out: what the adapter never
reads and the harness's vendor doesn't let us ship, such as its own prompt. Then run the agent's recorded test as a script for the expected
documents.

    LITELLM_BASE_URL=... python tst/manual/agents_atif/make_fixtures.py OUT AGENT"""
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tst.manual.agents_atif.record import spec_of  # noqa: E402

KEY = re.compile(r"sk-[A-Za-z0-9_-]{18,}")
#: What a fixture names the model endpoint as, in place of the one recorded through (``LITELLM_BASE_URL``'s origin).
ENDPOINT = "http://litellm.test"


def scrubbed(text: str) -> str:
    """``text`` with the recorded endpoint's origin, a deployment fact, named as ``ENDPOINT``."""
    parts = urlsplit(os.environ.get("LITELLM_BASE_URL", ""))
    if not parts.netloc:
        return text
    text = text.replace(f"{parts.scheme}://{parts.netloc}", ENDPOINT)
    if parts.hostname in text:
        raise SystemExit(f"the endpoint's host {parts.hostname} is still in a fixture; not written")
    return text


def usage_of(task: dict) -> dict | None:
    return next((part["data"]["usage"] for part in task["status"]["message"]["parts"]
                 if part.get("kind") == "data" and isinstance(part.get("data"), dict) and "usage" in part["data"]),
                None)


def shipped(entry: dict, unshipped: dict[str, tuple[str, ...]]) -> bool:
    record = entry.get("record") if isinstance(entry.get("record"), dict) else {}
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
    return event.get("kind") not in unshipped.get(entry.get("name"), ())


def main() -> None:
    out, agent = Path(sys.argv[1]) / sys.argv[2], sys.argv[2]
    unshipped = spec_of(agent).get("unshipped", {})
    fixtures = REPO / "tst" / "data" / f"{agent.replace('-', '_')}_atif"
    fixtures.mkdir(parents=True, exist_ok=True)
    version = (out / "cli_version.txt").read_text().split()
    cli = version[-1] if version else ""
    for folder in sorted(path for path in out.iterdir() if path.is_dir()):
        turns = []
        for path in sorted(folder.glob("turn-*.json"), key=lambda p: int(p.stem.split("-")[1])):
            recorded = json.loads(path.read_text())
            atif = recorded["atif"]
            if not isinstance(atif, dict) or "turn_context" not in atif:
                print(folder.name, path.name, "has no atif/1 read:", str(atif)[:200])
                continue
            native = recorded["native"]
            turns.append({"turn": atif["turn_context"], "native": native.get("trajectory", []) if isinstance(native, dict) else [],
                          "aux": [entry for entry in atif.get("aux") or [] if shipped(entry, unshipped)],
                          "usage": usage_of(recorded["task"])})
        if not turns:
            continue
        text = scrubbed(json.dumps({"scenario": folder.name, "cli": cli, "turns": turns}, indent=1,
                                   ensure_ascii=False) + "\n")
        if KEY.search(text):
            raise SystemExit(f"{folder.name}: a key-like string; not written")
        (fixtures / f"{folder.name}.json").write_text(text)
        print(folder.name, len(turns), "turns,", len(text) // 1024, "KB")


if __name__ == "__main__":
    main()
