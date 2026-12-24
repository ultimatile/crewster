"""Errors ``subprocess.run`` raises instead of returning an exit code.

Shared by the tests of helpers that report such an error as a plain
"no" / "unknown" result rather than letting it propagate.
"""

import pytest

COMMAND_ERROR_CASES = [
    pytest.param(FileNotFoundError("command"), id="command-missing"),
    pytest.param(ValueError("embedded null byte"), id="nul-in-argument"),
    pytest.param(
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        id="undecodable-output",
    ),
]
