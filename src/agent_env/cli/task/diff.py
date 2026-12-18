"""Compare what two attempts of a task ran, by the lock table."""

import json
from typing import Any, NoReturn, Optional

import click

from agent_env.task.drift import Comparison, Difference, Drift, Records, compare
from agent_env.task.store import find_task_instance

# A value longer than this is cut in the listing; --json prints it whole.
SHOWN_CHARS = 100
NOT_COMPARABLE = 2


@click.command("diff")
@click.argument("first")
@click.argument("second", required=False)
@click.option("--json", "as_json", is_flag=True, help="Print the comparison as JSON.")
def diff(first: str, second: Optional[str], as_json: bool):
    """List every difference between what two attempts of a task ran, as their run records keep it, each hard, soft
    or never drift by the lock table. FIRST and SECOND each name a task instance, for its latest attempt, or one of
    its attempts as INSTANCE@EPOCH. With FIRST alone, its first attempt is compared with its latest, as a run with its
    resume. Exits 0 when the two ran the same thing, 1 when they didn't (hard drift), 2 when they can't be compared,
    as when the store can't be read: so 1 is only ever a verdict."""
    try:
        a, b = _first_and_latest(first) if second is None else (_records(first), _records(second))
        comparison = compare(a, b)
    except Exception as e:
        _fail(f"{type(e).__name__}: {e}")
    if as_json:
        click.echo(json.dumps(comparison.to_dict(), indent=2, default=str))
    else:
        _echo(comparison)
    if not comparison.like_for_like:
        raise SystemExit(1)


def _records(spec: str) -> Records:
    instance_id, epoch = _parse(spec)
    instance = find_task_instance(instance_id)
    if instance is None:
        _fail(f"no task instance {instance_id!r}")
    try:
        return Records.of(instance, epoch)
    except LookupError as e:
        _fail(str(e))


def _first_and_latest(spec: str) -> tuple[Records, Records]:
    instance_id, epoch = _parse(spec)
    if epoch is not None:
        _fail(f"{spec}: name a second attempt to compare attempt {epoch} with")
    instance = find_task_instance(instance_id)
    if instance is None:
        _fail(f"no task instance {instance_id!r}")
    epochs = Records.epochs(instance)
    if len(epochs) < 2:
        _fail(f"instance {instance_id} has records of {len(epochs)} attempt{'s' * (len(epochs) != 1)}; name a second "
              "instance to compare it with")
    return Records.of(instance, epochs[0]), Records.of(instance, epochs[-1])


def _parse(spec: str) -> tuple[str, Optional[int]]:
    """``INSTANCE@EPOCH`` as the instance and the epoch, else the instance alone: an id may start with ``@``, as a
    local one does, so only a last ``@`` followed by digits names an attempt."""
    head, at, tail = spec.rpartition("@")
    return (head, int(tail)) if at and head and tail.isascii() and tail.isdigit() else (spec, None)


def _fail(message: str) -> NoReturn:
    click.echo(f"Error: {message}", err=True)
    raise SystemExit(NOT_COMPARABLE)


def _echo(comparison: Comparison) -> None:
    a, b = comparison.a, comparison.b
    click.echo(f"attempt {a.attempt_epoch} of {a.instance_id} -> attempt {b.attempt_epoch} of {b.instance_id}")
    for difference in comparison.differences:
        click.echo(f"  {difference.drift:<5}  {_line(difference)}")
    for note in comparison.not_compared:
        click.echo(f"  not compared: {note}")
    counts = ", ".join(f"{len(comparison.of(drift))} {drift}" for drift in Drift)
    if not comparison.like_for_like:
        verdict = "they didn't run the same thing"
    else:
        verdict = "the same thing ran" + (", in what both recorded" if comparison.not_compared else "")
    click.echo(f"{counts}: {verdict}" if comparison.differences else f"no differences: {verdict}")
    if comparison.regrade:
        click.echo("Their grades are under different result rules or verifier settings: regrade one under the other's "
                   "before comparing their scores.")


def _line(difference: Difference) -> str:
    where = " ".join([difference.row, *difference.key]) if difference.key else difference.row
    regrade = "  (regrade)" if difference.regrade else ""
    return f"{where}: {_shown(difference.old)} -> {_shown(difference.new)}{regrade}"


def _shown(value: Any) -> str:
    if value is None:
        return "-"
    text = value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)
    return text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS - 1] + "…"
