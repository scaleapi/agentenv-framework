"""A module outside the sandbox providers that starts a container notes the image it runs for the run that deploys it
(``images.note_image``, ``note_compose_images`` or ``deployed.ran_image``), so a run's records list it; one that starts
containers no run deploys says why here. A deploy path that forgets is otherwise silent: the image row is never drift
and a sandbox with nothing noted reads as one a resume carried over."""

import pathlib
import re

import pytest

SRC = pathlib.Path(__file__).resolve().parents[4] / "src" / "agent_env"
PROVIDERS = "providers/sandbox_providers/"
STARTS = re.compile(r'create_container\(|create_sandbox\(|docker run\b|"docker", "run"|"run", "-d"|"up", "-d"')
NOTES = re.compile(r"\bnote_image\(|\bnote_compose_images\(|\bran_image\(")
NO_RUNS_DEPLOYMENT = {
    "env/envs/computer/utils/boot.py": "boots a computer for env_computer_provider, which notes what it booted, and "
                                       "for a put's probes, which no run deploys",
    "env/envs/computer/utils/builder.py": "builds and checks a computer's images on a builder",
    "env/envs/computer/utils/thin_disk.py": "makes and boots disks on the composing machine",
    "store/image_store/local_registry_image_store.py": "starts this machine's registry, the image store",
    "task_step/task_steps/install_agent.py": "runs an agent's image briefly to read its card; what it installs runs "
                                             "in a deployment that notes its own",
}


def _starts_unnoted(source: str) -> bool:
    return bool(STARTS.search(source)) and not NOTES.search(source)


def test_every_module_that_starts_a_container_notes_its_image_or_says_why_not():
    unnoted = sorted(rel for path in SRC.rglob("*.py")
                     if not (rel := path.relative_to(SRC).as_posix()).startswith(PROVIDERS)
                     and _starts_unnoted(path.read_text()))

    assert unnoted == sorted(NO_RUNS_DEPLOYMENT), (
        "A module that starts a container notes its image with images.note_image (or note_compose_images, or "
        "deployed.ran_image) once it's recorded, or is listed in NO_RUNS_DEPLOYMENT with why no run deploys it. "
        f"Unlisted: {sorted(set(unnoted) - set(NO_RUNS_DEPLOYMENT))}; "
        f"listed but noting or starting none: {sorted(set(NO_RUNS_DEPLOYMENT) - set(unnoted))}")


@pytest.mark.parametrize("source", [
    "await provider.create_container(image_name=name)", "await sandbox.exec_script(f'docker run -d {image}')",
    'await sandbox.exec_with_output("sudo", "docker", "run", image)', 'docker("run", "-d", "--name", name)',
    'await sandbox.exec_with_output("sudo", *argv, "up", "-d")',
])
def test_the_guard_sees_each_way_of_starting_a_container(source):
    assert _starts_unnoted(source)
    assert not _starts_unnoted(f"{source}\nawait note_image(sandbox, 'x', asked(name))")
