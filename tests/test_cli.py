from click.testing import CliRunner

from gaugebench.cli import main


def test_cli_help_lists_all_subcommands() -> None:
    runner = CliRunner()
    outcome = runner.invoke(main, ["--help"])
    assert outcome.exit_code == 0
    for cmd in ("generate", "validate", "eval", "analyze", "dashboard", "all"):
        assert cmd in outcome.output
