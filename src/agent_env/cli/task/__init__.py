import click

from .create import create
from .diff import diff
from .get import get
from .get_instance import get_instance
from .lint import lint
from .run import run, run_batch
from .teardown import teardown
from .validate import validate


@click.group()
def task():
    """Task commands."""
    pass


task.add_command(create)
task.add_command(diff)
task.add_command(get)
task.add_command(get_instance)
task.add_command(lint)
task.add_command(run)
task.add_command(run_batch)
task.add_command(teardown)
task.add_command(validate)
