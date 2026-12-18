"""What ``.github/workflows/publish-pypi.yml`` relies on to publish the images agent-env ships, its infra images and its
agents', and record them in the wheel."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

from agent_env.env import bootstrap
from agent_env.env.published_images import BUNDLE_IMAGES, RELEASE_FILE
from tst.util.scripts import load_script

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((REPO / ".github" / "workflows" / "publish-pypi.yml").read_text())
JOBS = WORKFLOW["jobs"]
RECORD = str(RELEASE_FILE.relative_to(REPO))
# What installs or runs agent-env and its dependencies in a job.
_RUNS_DEPENDENCIES = re.compile(r"\buv (sync|run)\b|infra_images\.py")
# What reads the shipped bundles' folders: an image's tag, its build, and the wheel.
_READS_SHIPPED_SOURCES = re.compile(
    r"infra_images\.py (plan|write)|infra_build\.py build\b|docker build\b|uv build --no-sources --out-dir dist")
# The pin command, and not pin-pyproject, which pins the framework's own requirement.
_PIN = re.compile(r"python3 \.github/scripts/shipped_bundles\.py pin(?![\w-])")
_SCRIPT = "python3 .github/scripts/infra_build.py"


def _runs(job: str) -> list[str]:
    return [step.get("run", "") for step in JOBS[job]["steps"]]


def _step(job: str, step_id: str) -> dict:
    (step,) = [step for step in JOBS[job]["steps"] if step.get("id") == step_id]
    return step


def _writes(job: str) -> bool:
    permissions = JOBS[job].get("permissions", {})
    return any(access == "write" for access in permissions.values())


def _condition(job: str) -> str:
    return " ".join(JOBS[job]["if"].split())


def _finished(job: str) -> str:
    return f"""contains(fromJSON('["success", "skipped"]'), needs.{job}.result)"""


# What a job's own env can read; a step's can read the runner too (docs.github.com, "Context availability").
_JOB_ENV_CONTEXTS = {"github", "inputs", "matrix", "needs", "secrets", "strategy", "vars"}


def _job_env_contexts(jobs: dict) -> set[tuple[str, str]]:
    """Each (job, context) a job's own env reads: in each of its expressions, with their quoted strings left out, every
    name that opens a property path, not one that follows a dot or is part of a hyphened id (``needs.infra-plan``)."""
    return {(name, context) for name, body in jobs.items() for value in (body.get("env") or {}).values()
            for expression in re.findall(r"\$\{\{(.*?)\}\}", str(value))
            for context in re.findall(r"(?<![\w.-])([A-Za-z_][\w-]*)\.", re.sub(r"'[^']*'", "''", expression))}


def test_every_context_an_expression_reads_is_found_however_it_is_written():
    jobs = {"j": {"env": {"A": "${{ needs.build.outputs.path || runner.temp }}", "B": "${{ format('{0}.x', vars.y) }}",
                          "C": "plain.text ${{ matrix.arch }}", "D": "${{ needs.infra-plan.outputs.missing }}"}}}

    assert _job_env_contexts(jobs) == {("j", "needs"), ("j", "runner"), ("j", "vars"), ("j", "matrix")}


@pytest.mark.parametrize("path", sorted((REPO / ".github" / "workflows").glob("*.yml")), ids=lambda path: path.name)
def test_a_jobs_own_env_reads_only_the_contexts_a_job_has(path):
    """GitHub refuses the whole workflow file otherwise, so a release tag starts no run at all."""
    read = _job_env_contexts(yaml.safe_load(path.read_text()).get("jobs", {}))

    assert {(name, context) for name, context in read if context not in _JOB_ENV_CONTEXTS} == set()


@pytest.mark.parametrize("job", sorted(JOBS))
def test_a_job_that_installs_agent_env_holds_no_token_that_writes(job):
    """Then a dependency's code never runs where a token can push an image, publish to PyPI or edit the repository."""
    if any(_RUNS_DEPENDENCIES.search(run) for run in _runs(job)):
        assert not _writes(job), f"{job} installs agent-env and holds {JOBS[job]['permissions']}"


def test_the_jobs_that_push_or_publish_check_what_they_are_handed():
    """The script's wanted, build and publish check each entry before anything else (``test_infra_build_script``)."""
    assert _step("infra-build", "wanted")["run"] == f'{_SCRIPT} wanted "$ENTRY"'
    assert f'{_SCRIPT} build "$ENTRY" "$ARCH"' in _runs("infra-build")
    assert _runs("infra-publish")[-1] == f'{_SCRIPT} publish "$MISSING"'
    assert "infra_build.py verify-record " + RECORD in _step("framework", "record")["run"]


@pytest.mark.parametrize("job", ["infra-build", "agent-build", "disk-build"])
def test_a_published_tag_is_never_built_again(job):
    """Nor moved: publish leaves a tag the registry serves as it is (``test_infra_build_script``)."""
    steps = JOBS[job]["steps"]

    assert all(step.get("if") == "steps.wanted.outputs.build == 'true'"
               for step in steps[steps.index(_step(job, "wanted")) + 1:])


@pytest.mark.parametrize(("job", "infra_job", "listed"), [("agent-build", "infra-build", "missing_agents"),
                                                          ("agent-publish", "infra-publish", "missing_agents"),
                                                          ("disk-publish", "infra-publish", "missing_disks")])
def test_the_agent_and_disk_image_jobs_are_the_infra_image_jobs_on_their_lists(job, infra_job, listed):
    """So each check here on how the infra images are built, pushed and tagged holds for the agents' images and the
    disk forms too."""
    def body(name: str) -> dict:
        return {key: value for key, value in JOBS[name].items() if key not in ("needs", "if")}

    assert yaml.safe_load(yaml.safe_dump(body(infra_job)).replace("missing_infra", listed)) == body(job)


def test_the_disk_build_is_the_infra_build_but_for_the_launcher_it_pulls_builds_and_boots_the_disk_in():
    infra, disk = JOBS["infra-build"], JOBS["disk-build"]
    own = re.compile(r"mirror_base_images\.py|infra_build\.py smoke")

    assert {key: disk[key] for key in ("runs-on", "timeout-minutes", "permissions", "env")} == {
        key: infra[key] for key in ("runs-on", "timeout-minutes", "permissions", "env")}
    assert [step for step in disk["steps"] if step in infra["steps"]] == [
        step for step in infra["steps"] if not own.search(step.get("run", ""))]


@pytest.mark.parametrize("job", ["infra-build", "infra-publish", "agent-build", "agent-publish", "disk-build",
                                 "disk-publish"])
def test_nothing_is_pushed_before_mains_ci_passes(job):
    """A condition with ``!cancelled()`` runs whatever the jobs it needs ended as, so it checks main-ci's itself."""
    assert "main-ci" in JOBS[job]["needs"]
    assert "!cancelled()" not in JOBS[job]["if"] or "needs.main-ci.result == 'success'" in JOBS[job]["if"]


def test_a_failed_infra_image_job_sends_neither_package_to_pypi():
    """The protocol runs with publishing off, or once each infra image job succeeded or had nothing to do."""
    assert {"infra-plan", "infra-build", "infra-publish"} <= set(JOBS["protocol"]["needs"])
    assert _condition("protocol").startswith("!cancelled()")
    assert (f"(needs.infra-plan.result == 'skipped' || (needs.infra-plan.result == 'success' "
            f"&& {_finished('infra-build')} && {_finished('infra-publish')}))") in _condition("protocol")


def test_the_agents_images_are_built_once_the_protocol_they_install_is_on_pypi():
    """An agent's protocol floor may name the version this release publishes; run by hand, none is published."""
    assert "protocol" in JOBS["agent-build"]["needs"]
    assert ("(needs.protocol.result == 'success' || (github.event_name == 'workflow_dispatch' "
            "&& needs.protocol.result == 'skipped'))") in _condition("agent-build")


def test_the_framework_waits_for_every_image_job():
    """It runs with publishing off, or once the record is made, which runs only after every image job did."""
    assert {"infra-plan", "infra-record"} <= set(JOBS["framework"]["needs"])
    assert _condition("framework").startswith("!cancelled()")
    assert ("(needs.infra-plan.result == 'skipped' || (needs.infra-plan.result == 'success' "
            "&& needs.infra-record.result == 'success'))") in _condition("framework")
    for image_job in ("infra-build", "infra-publish", "agent-build", "agent-publish", "disk-build", "disk-publish"):
        assert image_job in JOBS["infra-record"]["needs"] and _finished(image_job) in _condition("infra-record")


def test_every_job_that_reads_the_shipped_bundles_pins_the_protocol_first():
    """The pin is a source of the shipped envs: a job without it would tag, build, record or ship other sources."""
    readers = {job: "\n".join(_runs(job)) for job in JOBS if _READS_SHIPPED_SOURCES.search("\n".join(_runs(job)))}

    assert set(readers) == {"infra-plan", "infra-build", "agent-build", "disk-build", "infra-record", "framework"}
    for job, runs in readers.items():
        pins = [pin.start() for pin in _PIN.finditer(runs)]
        assert len(pins) == 1 and pins[0] < _READS_SHIPPED_SOURCES.search(runs).start(), job


def test_the_pin_changes_no_published_images_sources():
    """A published image is built again only when its folder changes: a protocol pin in it would build a new one every
    release, and an infra image, built before the protocol is on PyPI, couldn't install the version pinned."""
    shipped_bundles = load_script("shipped_bundles.py")
    pinned = [path for path in shipped_bundles.requirements_files()
              if any(line.startswith(shipped_bundles.PROTOCOL) for line in path.read_text().splitlines())]

    assert pinned
    assert not [(image.name, path) for image in bootstrap.PUBLISHED_IMAGES for path in pinned
                if path.is_relative_to(image.dockerfile.parent)]
    assert BUNDLE_IMAGES and all(image in bootstrap.PUBLISHED_IMAGES for image in BUNDLE_IMAGES)


def test_the_github_release_is_created_whenever_the_framework_is_published():
    """With no new image the image jobs are skipped, and a job's default condition skips it after any skipped job."""
    assert " ".join(JOBS["release"]["if"].split()) == "!cancelled() && needs.framework.result == 'success'"


def test_the_wheel_carries_the_checked_record_where_an_install_reads_it():
    step = _step("framework", "record")

    assert step["env"]["RECORD"] == "${{ needs.infra-record.outputs.record }}"
    assert f"""printf '%s\\n' "$RECORD" > {RECORD}""" in step["run"]


def test_the_record_ships_in_the_sdist_and_the_wheel_and_git_ignores_it():
    targets = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]

    assert RECORD in targets["wheel"]["artifacts"] and RECORD in targets["sdist"]["artifacts"]
    assert RECORD in (REPO / ".gitignore").read_text().splitlines()


def test_the_release_notes_list_the_checked_record():
    (create,) = [step for step in JOBS["release"]["steps"] if "gh release create" in step.get("run", "")]

    assert JOBS["framework"]["outputs"]["record"] == "${{ steps.record.outputs.record }}"
    assert create["env"]["RECORD"] == "${{ needs.framework.outputs.record }}"
    assert "Images published for this release, by digest:" in create["run"]


def test_nothing_reaches_pypi_from_a_run_by_hand():
    assert "github.event_name == 'push'" in JOBS["protocol"]["if"]
    assert "needs.protocol.result == 'success'" in JOBS["framework"]["if"]


@pytest.mark.parametrize("job", ["main-ci", "infra-plan"])
def test_a_run_by_hand_goes_ahead_only_on_main_or_a_release_tag(job):
    """main-ci waits for CI runs on main, which a branch has none of: off main, every job is skipped instead."""
    assert "github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/tags/v')" in JOBS[job]["if"]


def test_a_build_pulls_its_base_images_from_the_mirror_first():
    """public.ecr.aws can rate-limit a hosted runner's anonymous pulls for hours; the build pulls from it only what the
    mirror doesn't give."""
    (step,) = [step for step in JOBS["infra-build"]["steps"] if "mirror_base_images.py" in step.get("run", "")]
    build = "\n".join(_runs("infra-build"))

    assert step["run"] == 'python3 .github/scripts/mirror_base_images.py "$DOCKERFILE"'
    assert step["if"] == "steps.wanted.outputs.build == 'true'"
    assert build.index("mirror_base_images.py") < build.index("infra_build.py build")


def test_what_a_registry_can_rate_limit_is_tried_again():
    """A 429 on a base image's pull would fail the build, and with it the release's PyPI jobs; the script's build and
    publish try again themselves (``test_infra_build_script``)."""
    build = "\n".join(_runs("infra-build"))

    assert 'infra_build.py retry docker push "$BUILT"' in build
    assert JOBS["infra-build"]["strategy"]["max-parallel"] <= 4


def test_every_local_registry_pulls_its_image_with_retry_before_it_starts():
    """mirror.gcr.io rate-limits anonymous pulls, and a bare ``docker run`` of the registry failed its job on one."""
    pull = "infra_build.py retry docker pull --quiet mirror.gcr.io/library/registry:2"
    workflows = {path.name: yaml.safe_load(path.read_text()) for path in (REPO / ".github" / "workflows").glob("*.yml")}
    jobs = {(name, job_id): job for name, flow in workflows.items() for job_id, job in flow["jobs"].items()}
    starts = [(key, step["run"]) for key, job in jobs.items() for step in job.get("steps", [])
              if "--name registry" in step.get("run", "")]

    assert len(starts) == 5
    for key, run in starts:
        assert pull in run and run.index(pull) < run.index("docker run"), key
    assert not [key for key, job in jobs.items() if "registry" in job.get("services", {})]


def test_the_folders_a_computers_compose_writes_are_made_before_docker_mounts_one():
    """Docker makes a missing folder it mounts root's, and the compose then can't write its record beside it, as
    v0.9.1544's couldn't."""
    (start,) = [run for run in _runs("computer-build") if "--name registry" in run]

    made = 'mkdir -p "$RUNNER_TEMP/computers/registry" "$RUNNER_TEMP/computers/composed"'
    assert made in start and start.index(made) < start.index("docker run")


def test_the_computers_compose_is_tried_again_in_fresh_stores_while_pypi_doesnt_list_the_protocol():
    """Its resolve asks PyPI for the protocol the release published moments earlier, as v0.9.1543's did, too soon."""
    (compose,) = [run for run in _runs("computer-build") if "release_computers.py compose" in run]
    tried = "python3 .github/scripts/infra_build.py retry sh -c 'rm -rf \"$XDG_STATE_HOME\" &&"

    assert tried in compose and compose.index(tried) < compose.index("release_computers.py compose")


def test_every_infra_image_pins_its_bases_by_digest_and_dependabot_bumps_them():
    """A release rebuilds an image only when its sources change, so a base behind a bare tag never picks up its
    fixes; pinned, the pin is a source, and Dependabot bumping it is what rebuilds and republishes the image. A base a
    build arg names is another published image, whose tag is a source of this one's."""
    dependabot = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text())
    (docker,) = [update for update in dependabot["updates"] if update["package-ecosystem"] == "docker"]

    for image in bootstrap.PUBLISHED_IMAGES:
        text = image.dockerfile.read_text()
        stages = set(re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, re.IGNORECASE | re.MULTILINE))
        bases = [ref for ref in re.findall(r"^FROM\s+(?:--\S+\s+)*(\S+)", text, re.IGNORECASE | re.MULTILINE)
                 if ref not in stages and ref != "scratch" and not ref.startswith("${")]
        assert bases and all(re.search(r"@sha256:[0-9a-f]{64}$", ref) for ref in bases), (image.name, bases)
        assert f"/{image.dockerfile.parent.relative_to(REPO)}" in docker["directories"], image.name


def test_dependabot_proposes_a_bases_fixes_and_never_an_upgrade():
    """A base's digest and patch updates are its fixes; its next major or minor version (postgres 16 to 18) changes what
    the images run on, and is made by hand."""
    dependabot = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text())
    (docker,) = [update for update in dependabot["updates"] if update["package-ecosystem"] == "docker"]

    assert {"dependency-name": "*", "update-types": ["version-update:semver-major", "version-update:semver-minor"]} in (
        docker["ignore"])


def test_a_disk_form_is_built_over_its_bases_published_image_with_the_published_tools_and_booted_before_its_push():
    """Its base's image, an agent image, and the disk tools, an infra image, are published first; its build is checked
    and pushed as the infra images' are."""
    build = "\n".join(_runs("disk-build"))

    assert {"infra-publish", "agent-publish"} <= set(JOBS["disk-build"]["needs"])
    assert all(_finished(job) in _condition("disk-build") for job in ("infra-publish", "agent-publish"))
    assert (build.index(f'{_SCRIPT} build "$ENTRY" "$ARCH"') < build.index("docker build -q -t agentenv-qemu-launcher ")
            < build.index(f'{_SCRIPT} smoke "$NAME" "$BUILT" --launcher agentenv-qemu-launcher')
            < build.index('docker push "$BUILT"'))
