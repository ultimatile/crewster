"""Assertions on CLI results shared by the CLI and integration suites."""

from typer.testing import Result


def assert_no_traceback(result: Result) -> None:
    """The command raised nothing other than ``SystemExit`` (no traceback)."""
    assert result.exception is None or isinstance(result.exception, SystemExit)


def assert_error(result: Result, message: str) -> None:
    """The command stopped with exit 1 and ``message`` on stderr, not stdout."""
    assert result.exit_code == 1
    assert message in result.stderr
    assert message not in result.stdout
    assert_no_traceback(result)
