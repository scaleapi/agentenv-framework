import click

from .export import export
from .renormalize import renormalize


@click.group()
def trajectory():
    """Trajectory commands: a stored run's atif/1 copies, exported or renormalized."""
    pass


trajectory.add_command(export)
trajectory.add_command(renormalize)
