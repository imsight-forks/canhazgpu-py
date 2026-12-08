"""Command-line interface for canhazgpu."""

from argparse import ArgumentParser
from importlib.metadata import version


def main() -> None:
    """Display help or the installed package version."""
    parser = ArgumentParser(
        prog="canhazgpu",
        description="Cooperative GPU reservations for shared development hosts.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('canhazgpu-py')}",
    )
    parser.parse_args()
    parser.print_help()
