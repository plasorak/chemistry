import click
import click_shell
from rich.console import Console
from story_agent import agent as story_agent
from chem_agent import agent as chem_agent

console = Console()

@click_shell.shell(prompt="chem-agent > ")
def the_shell():
    pass

@the_shell.command("chem_agent")
@click.argument("message", nargs=-1)
def chemistry(message):
    message = " ".join(message)
    console.print(f"You asked: {message}")
    chem_agent.invoke({"initial_prompt": message})

if __name__ == "__main__":
    the_shell()