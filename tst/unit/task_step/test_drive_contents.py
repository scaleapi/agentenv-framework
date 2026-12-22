"""A universe built from gdrive's /export-state takes its file bytes from the source universe's data zip, or marks the file."""
from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
import zlib

import pytest

from agent_env.artifact import EnvironmentArtifact, EnvironmentUniverseArtifact, FileArtifact
from agent_env.task_step.snapshot_utils import drive_contents
from agent_env.task_step.snapshot_utils.drive_contents import CHANGED, MISSING_KEY, NEW, NO_SOURCE, carry_into
from agent_env.task_step.task_steps.multienv_validator.verify_universe_roundtrip import VerifyUniverseLoadExportRoundtripStep
from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep

PRIYA = "priya.raman@gmail.com"
APARTMENT = "1Fq7Lr2kXvN0pS9tWmYc3HdBe5UiOa8Zg"
LEASE = "1pRq3Xm8Ls5Vn0Kd7TzWb2Yc9HeUo4JgA"
PHOTO = "1iM8gN3kWq6Xr9Lm0VdYs2Zc5HeUo7JgS"
BUDGET = "1bD5gT2kWn8Xq0Lr3VmYs7Zc9HeUp4JoF"
CHECKLIST = "1sH4nB7kWq0Xr2Lm5VdYt8Zc3HeUo9JgP"
QUOTE = "1qT9rI2kWq5Xr7Lm1VnYs4Zc8HeUo0JgK"
LEASE_COPY = "1cL6pX2kWq4Xr8Lm1VdYs3Zc9HeUo5JgN"

LEASE_PATH = f"{PRIYA}/Apartment/Lease - 418 Alder St Apt 3.pdf"
PHOTO_PATH = f"{PRIYA}/Apartment/Move-in walkthrough - kitchen.png"
BUDGET_PATH = f"{PRIYA}/Apartment/Household budget 2026.csv"


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(range(256)) * 64)) + chunk(b"IEND", b""))


LEASE_PDF = (b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
             b"(Residential Lease Agreement - 418 Alder St, Apt 3, Portland OR 97209 - term 2026-01-01 to 2026-12-31)\n"
             b"%%EOF\n")
PHOTO_PNG = _png(4032, 3024)
BUDGET_CSV = (b"Month,Rent,Groceries,Utilities,Internet\n2026-10,2450.00,612.40,138.20,65.00\n"
              b"2026-11,2450.00,587.95,151.10,65.00\n")
# The budget after the run added December's row.
BUDGET_CSV_RUN = BUDGET_CSV + b"2026-12,2450.00,640.10,162.75,65.00\n"
QUOTE_PDF = b"%PDF-1.7\n(Renters insurance quote - Lemonade - $14.25/month, $25,000 personal property)\n%%EOF\n"
INDEX = (b'{"format": "content_text/v1", "extractors": {"pypdf": "5.1.0"}}\n'
         + json.dumps({"content_path": LEASE_PATH, "mime_type": "application/pdf",
                       "text": "Residential Lease Agreement - 418 Alder St", "crc32": zlib.crc32(LEASE_PDF)}).encode() + b"\n")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_row(fid, name, mime, parent=None, content_path=None, size=None):
    """A drive_files row of the source universe's data.json, as gdrive's export_snapshot writes it."""
    return {"id": fid, "name": name, "mime_type": mime, "parents": [parent] if parent else [], "owner_email": PRIYA,
            "owners": [PRIYA], "created_time": "2026-01-04T18:22:41Z", "modified_time": "2026-11-30T02:14:09Z",
            "content_path": content_path, "size": size}


def _export_row(fid, name, mime, parent=None, data=None, *, hashed=True):
    """A drive_files row of /export-state: Drive's REST shape, its contents named by sha256 (``hashed``) and size."""
    row = {"id": fid, "name": name, "mimeType": mime, "parents": [parent] if parent else None,
           "owners": [{"emailAddress": PRIYA, "displayName": "Priya Raman"}], "modifiedTime": "2026-12-20T23:41:52Z",
           "createdTime": "2026-01-04T18:22:41Z", "ownedByMe": True}
    if data is not None:
        row["size"] = str(len(data))
        if hashed:
            row["sha256"] = _sha(data)
    return row


def _source_zip() -> bytes:
    rows = [_source_row(APARTMENT, "Apartment", "application/vnd.google-apps.folder"),
            _source_row(LEASE, "Lease - 418 Alder St Apt 3.pdf", "application/pdf", APARTMENT, LEASE_PATH, len(LEASE_PDF)),
            _source_row(PHOTO, "Move-in walkthrough - kitchen.png", "image/png", APARTMENT, PHOTO_PATH, len(PHOTO_PNG)),
            _source_row(BUDGET, "Household budget 2026.csv", "text/csv", APARTMENT, BUDGET_PATH, len(BUDGET_CSV)),
            _source_row(CHECKLIST, "Moving checklist", "application/vnd.google-apps.document", APARTMENT)]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.json", json.dumps({"drive_users": [{"id": "108245913377021846513", "email": PRIYA,
                                                               "display_name": "Priya Raman"}], "drive_files": rows}))
        zf.writestr(f"root/{LEASE_PATH}", LEASE_PDF)
        zf.writestr(zipfile.ZipInfo(f"root/{PHOTO_PATH}"), PHOTO_PNG, compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"root/{BUDGET_PATH}", BUDGET_CSV)
        zf.writestr("index/content_text.jsonl", INDEX)
    return out.getvalue()


def _run_export(hashed: bool = True) -> dict:
    """/export-state after a run that added a row to the budget, saved a quote and copied the lease."""
    return {"drive_users": [{"id": "108245913377021846513", "emailAddress": PRIYA, "displayName": "Priya Raman"}],
            "drive_files": [
                _export_row(APARTMENT, "Apartment", "application/vnd.google-apps.folder"),
                _export_row(LEASE, "Lease - 418 Alder St Apt 3.pdf", "application/pdf", APARTMENT, LEASE_PDF, hashed=hashed),
                _export_row(PHOTO, "Move-in walkthrough - kitchen.png", "image/png", APARTMENT, PHOTO_PNG, hashed=hashed),
                _export_row(BUDGET, "Household budget 2026.csv", "text/csv", APARTMENT, BUDGET_CSV_RUN, hashed=hashed),
                _export_row(CHECKLIST, "Moving checklist", "application/vnd.google-apps.document", APARTMENT),
                _export_row(QUOTE, "Renters insurance quote - Lemonade.pdf", "application/pdf", APARTMENT, QUOTE_PDF,
                            hashed=hashed),
                _export_row(LEASE_COPY, "Copy of Lease - 418 Alder St Apt 3.pdf", "application/pdf", APARTMENT, LEASE_PDF,
                            hashed=hashed),
            ]}


def _loaded(bundle: bytes) -> tuple[dict, dict[str, bytes]]:
    """The rows and each file's bytes by id, as gdrive's zip load takes them."""
    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        rows = {row["id"]: row for row in json.loads(zf.read("data.json"))["drive_files"]}
        return rows, {fid: zf.read(f"root/{row['content_path']}") for fid, row in rows.items() if row.get("content_path")}


def _source_universe(tmp_path, gmail_state: dict) -> EnvironmentUniverseArtifact:
    (tmp_path / "gdrive.zip").write_bytes(_source_zip())
    (tmp_path / "gmail.json").write_text(json.dumps(gmail_state))
    gdrive = EnvironmentArtifact.put("priya-home-gdrive", environment_name="gdrive", file_artifact=FileArtifact.put(
        "priya-home-gdrive-file", description="Priya's Drive", file_path=str(tmp_path / "gdrive.zip")))
    gmail = EnvironmentArtifact.put("priya-home-gmail", environment_name="gmail", file_artifact=FileArtifact.put(
        "priya-home-gmail-file", description="Priya's mail", file_path=str(tmp_path / "gmail.json")))
    return EnvironmentUniverseArtifact.put("priya-home", environment_artifacts=[gdrive, gmail])


GMAIL = {"messages": [{"id": "18c2f4a9d1e07b3a", "from": "leasing@alderstreetapts.com", "to": [PRIYA],
                       "subject": "Your December rent receipt", "date": "2026-12-01T15:02:11Z"}]}


def _carried(tmp_path, export: dict, source) -> tuple:
    json_path, zip_path = tmp_path / "export.json", tmp_path / "export.zip"
    json_path.write_text(json.dumps(export))
    return carry_into("gdrive", str(json_path), source, str(zip_path)), json_path, zip_path


def test_a_run_export_takes_unchanged_and_copied_files_bytes_from_the_source_and_marks_the_rest(local_stores, tmp_path):
    (source, _) = _source_universe(tmp_path, GMAIL).get_environment_artifacts()

    carried, _, zip_path = _carried(tmp_path, _run_export(), source)

    rows, contents = _loaded(zip_path.read_bytes())
    assert carried.bundled and carried.carried == 3
    assert contents == {LEASE: LEASE_PDF, PHOTO: PHOTO_PNG, LEASE_COPY: LEASE_PDF}
    assert carried.missing == {BUDGET: CHANGED, QUOTE: NEW}
    assert {fid: row.get(MISSING_KEY) for fid, row in rows.items() if MISSING_KEY in row} == carried.missing
    # The export is kept as it was: its rows say what the run left, each named by the hash its bytes have.
    assert rows[LEASE]["sha256"] == _sha(contents[LEASE]) and rows[CHECKLIST].get("content_path") is None
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.read("index/content_text.jsonl") == INDEX
        assert zf.getinfo(f"root/{PHOTO_PATH}").compress_type == zipfile.ZIP_STORED
        assert f"root/{BUDGET_PATH}" not in zf.namelist()
        # The copy's bytes are its own member, so a later edit to one file never changes the other.
        assert rows[LEASE_COPY]["content_path"] != rows[LEASE]["content_path"]


def test_an_export_without_sha256_matches_by_id_and_a_size_change_marks_the_file(local_stores, tmp_path):
    (source, _) = _source_universe(tmp_path, GMAIL).get_environment_artifacts()

    carried, _, zip_path = _carried(tmp_path, _run_export(hashed=False), source)

    _, contents = _loaded(zip_path.read_bytes())
    assert contents == {LEASE: LEASE_PDF, PHOTO: PHOTO_PNG}
    assert carried.missing == {BUDGET: CHANGED, QUOTE: NEW, LEASE_COPY: NEW}


def test_without_a_source_data_zip_the_export_stays_json_with_each_file_that_has_contents_marked(tmp_path):
    carried, json_path, zip_path = _carried(tmp_path, _run_export(), None)

    rows = {row["id"]: row for row in json.loads(json_path.read_text())["drive_files"]}
    assert not carried.bundled and not zip_path.exists()
    assert carried.missing == {fid: NO_SOURCE for fid in (LEASE, PHOTO, BUDGET, QUOTE, LEASE_COPY)}
    assert {fid for fid, row in rows.items() if row.get(MISSING_KEY) == NO_SOURCE} == set(carried.missing)


def test_a_source_holding_a_json_state_carries_nothing_and_marks_the_files(local_stores, tmp_path):
    (_, gmail) = _source_universe(tmp_path, GMAIL).get_environment_artifacts()

    carried, _, zip_path = _carried(tmp_path, _run_export(), gmail)

    assert not carried.bundled and not zip_path.exists() and len(carried.missing) == 5


def test_an_export_that_is_not_a_drive_export_is_left_as_it_is(tmp_path):
    json_path = tmp_path / "export.json"
    json_path.write_text(json.dumps(GMAIL))

    assert carry_into("gdrive", str(json_path), None, str(tmp_path / "export.zip")) is None
    assert json.loads(json_path.read_text()) == GMAIL


def test_only_gdrive_carries_contents():
    assert drive_contents.carries_contents("gdrive")
    assert not any(map(drive_contents.carries_contents, ("gmail", "slack", "gcal", "github")))


class _Named:
    def __init__(self, name):
        self.environment_name = name


class _Env:
    id = "priya-household"
    version = 2

    def __init__(self, *names):
        self.mcp_server_envs = [_Named(name) for name in names]


@pytest.mark.asyncio
async def test_a_snapshot_of_the_run_reloads_with_the_source_universes_bytes(local_stores, monkeypatch, tmp_path):
    """Round trip: a universe, a run that changes it, its snapshot through /export-state, and the snapshot loaded."""
    _source_universe(tmp_path, GMAIL)
    exports = {"gdrive": json.dumps(_run_export()), "gmail": json.dumps(GMAIL, indent=1)}

    async def export(gateway_url, name, tmp, timeout, deployed=None, data_get_params=None, **_):
        with open(tmp, "w") as f:
            f.write(exports[name])
        return ".json"

    monkeypatch.setattr(SnapshotEnvTaskStep, "_export_environment_to_file", staticmethod(export))

    result = await SnapshotEnvTaskStep.snapshot_env_state(env=_Env("gdrive", "gmail"), gateway_url="https://gw",
                                                          snapshot_id="priya-home-after-run",
                                                          original_universe_artifact_id="priya-home")

    environments = {e.environment_name: e for e in
                    EnvironmentUniverseArtifact.get(result.environment_universe_artifact_id).get_environment_artifacts()}
    drive, mail = environments["gdrive"].get_file_artifact(), environments["gmail"].get_file_artifact()
    rows, contents = _loaded(drive.load())
    assert drive.filename.endswith(".zip") and "contents of 3 files carried from priya-home-gdrive-file v1" in drive.description
    assert contents == {LEASE: LEASE_PDF, PHOTO: PHOTO_PNG, LEASE_COPY: LEASE_PDF}
    assert {fid: row[MISSING_KEY] for fid, row in rows.items() if MISSING_KEY in row} == {BUDGET: CHANGED, QUOTE: NEW}
    # Every other service is stored exactly as it exported.
    assert mail.filename.endswith(".json") and mail.load() == exports["gmail"].encode()
    assert mail.description == "State snapshot of gmail from env priya-household"


@pytest.mark.asyncio
async def test_a_snapshot_with_no_universe_loaded_marks_the_drive_files_with_contents(local_stores, monkeypatch):
    async def export(gateway_url, name, tmp, timeout, deployed=None, data_get_params=None, **_):
        with open(tmp, "w") as f:
            json.dump(_run_export(), f)
        return ".json"

    monkeypatch.setattr(SnapshotEnvTaskStep, "_export_environment_to_file", staticmethod(export))

    result = await SnapshotEnvTaskStep.snapshot_env_state(env=_Env("gdrive"), gateway_url="https://gw", snapshot_id="adhoc")

    (environment,) = EnvironmentUniverseArtifact.get(result.environment_universe_artifact_id).get_environment_artifacts()
    rows = json.loads(environment.get_file_artifact().load())["drive_files"]
    assert sorted(row["id"] for row in rows if row.get(MISSING_KEY) == NO_SOURCE) == sorted(
        [LEASE, PHOTO, BUDGET, QUOTE, LEASE_COPY])


def test_the_roundtrip_validators_export_reloads_with_the_universes_bytes(local_stores, tmp_path):
    """The validator exports right after loading the universe, so every file's bytes come back from it."""
    universe = _source_universe(tmp_path, GMAIL)
    loaded = {"drive_users": _run_export()["drive_users"],
              "drive_files": [_export_row(LEASE, "Lease - 418 Alder St Apt 3.pdf", "application/pdf", APARTMENT, LEASE_PDF),
                              _export_row(PHOTO, "Move-in walkthrough - kitchen.png", "image/png", APARTMENT, PHOTO_PNG),
                              _export_row(BUDGET, "Household budget 2026.csv", "text/csv", APARTMENT, BUDGET_CSV)]}
    export1 = {"gdrive": loaded, "gmail": GMAIL}
    step = VerifyUniverseLoadExportRoundtripStep(id="rt", version=None, env_id="priya-household",
                                                 universe_artifact_id="priya-home", emit_file_artifact_universe=True)

    exported = step._create_universe_artifact(universe.get_environment_artifacts(), export1, env_version=2, universe_version=1)
    fau = step._create_file_artifact_universe(universe.get_environment_artifacts(), exported, export1, 2, 1, export1)

    files = {e.environment_name: e.get_file_artifact() for e in exported.get_environment_artifacts()}
    rows, contents = _loaded(files["gdrive"].load())
    assert contents == {LEASE: LEASE_PDF, PHOTO: PHOTO_PNG, BUDGET: BUDGET_CSV}
    assert not any(MISSING_KEY in row for row in rows.values())
    assert json.loads(files["gmail"].load()) == GMAIL
    # The judge reads each export_1 as the JSON state the verdict compared.
    judged = fau.get_file_artifacts()
    assert json.loads(judged["export_1/gdrive.json"].load()) == loaded
    assert judged["export_1/gmail.json"].id == files["gmail"].id
