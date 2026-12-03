import typer
from rich.console import Console

# Import commands
from sam3d_aux.commands.serve import serve

console = Console()

# Initialize Typer with Rich markup mode
app = typer.Typer(
    name="sam3d-aux",
    help="SAM 3D AUX Command Line Interface",
    rich_markup_mode="rich",
    no_args_is_help=True,
)

# Register subcommands
# Extract command uses callback directly, so we can wrap it as a command here
app.command(name="serve", help="Start API server")(serve)


@app.callback()
def main():
    """
    [bold blue]SAM 3D AUX CLI[/bold blue]

    A command-line tool for ...
    """

    # In a full implementation, you'd store `verbose` and `device` in a global context or config.
    # For now, commands accept their own `--device` flag as well.


if __name__ == "__main__":
    app()
