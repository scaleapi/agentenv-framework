import click

from .export import export


@click.group()
def trajectory():
    """Trajectory commands: a stored run's atif/1 copies."""
    pass


trajectory.add_command(export)
