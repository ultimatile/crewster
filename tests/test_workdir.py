"""Remote workdir resolution tests"""

import pytest

from crewster.config import SHELL_SPECIAL
from crewster.ssh import CommandResult, SSHError, SSHManager
from crewster.workdir import resolve_workdir


class FakeRemote(SSHManager):
    """Answers ``printenv NAME`` from ``env`` and records each name looked up."""

    def __init__(self, **env: str) -> None:
        super().__init__(host="myhpc")
        self.env = env
        self.lookups: list[str] = []

    def run_command(
        self,
        cmd: str,
        args: list[str] | None = None,
        input_text: str | None = None,
    ) -> CommandResult:
        assert cmd == "printenv" and args is not None and input_text is None
        (name,) = args
        self.lookups.append(name)
        if name not in self.env:
            raise SSHError(
                f"SSH command failed (exit 1): printenv {name}", returncode=1
            )
        return CommandResult(returncode=0, stdout=f"{self.env[name]}\n", stderr="")


@pytest.mark.parametrize(
    ("workdir", "expected"),
    [
        ("~", "/home/alice"),
        ("~/proj", "/home/alice/proj"),
        ("~/${USER}/proj", "/home/alice/alice/proj"),
        ("/scratch/${USER}/proj", "/scratch/alice/proj"),
        ("/scratch/$USER/proj", "/scratch/alice/proj"),
        ("/scratch/$USER", "/scratch/alice"),
        ("$HOME/proj", "/home/alice/proj"),
        ("/work/$GROUP/${USER}_dev", "/work/phys/alice_dev"),
        # A value is not scanned again.
        ("/scratch/$TILDE/proj", "/scratch/~/proj"),
    ],
)
def test_references_are_replaced_with_remote_values(
    workdir: str, expected: str
) -> None:
    ssh = FakeRemote(HOME="/home/alice", USER="alice", GROUP="phys", TILDE="~")
    assert resolve_workdir(ssh, workdir) == expected


@pytest.mark.parametrize(
    "workdir", ["/scratch/proj", "proj", "/scratch/~/proj", "/a b;c/proj"]
)
def test_path_without_references_needs_no_ssh(workdir: str) -> None:
    ssh = FakeRemote()
    assert resolve_workdir(ssh, workdir) == workdir
    assert ssh.lookups == []


def test_repeated_reference_is_looked_up_once() -> None:
    ssh = FakeRemote(HOME="/home/alice", USER="alice")
    resolved = resolve_workdir(ssh, "~/$USER/${USER}$HOME")
    assert resolved == "/home/alice/alice/alice/home/alice"
    assert sorted(ssh.lookups) == ["HOME", "USER"]


@pytest.mark.parametrize(
    "workdir",
    [
        "/scratch/$(id)/proj",
        "/scratch/`id`/proj",
        "/scratch/${USER:-bob}/proj",
        "/scratch/${USER@P}/proj",
        "/scratch/$$USER/proj",
        "/scratch/$1/proj",
        "/scratch/\\${USER}/proj",
        '/scratch/"${USER}"/proj',
        "/scratch/${USER}/a\nb",
        "/scratch/${USER}/a\x00b",
    ],
)
def test_other_expansions_and_unsafe_characters_fail_before_ssh(workdir: str) -> None:
    ssh = FakeRemote(USER="alice")
    with pytest.raises(ValueError, match="unsupported characters"):
        resolve_workdir(ssh, workdir)
    assert ssh.lookups == []


@pytest.mark.parametrize(
    ("workdir", "path"),
    [("~bob", "~bob"), ("~bob/$USER", "~bob/alice"), ("$TILDE/proj", "~/proj")],
)
def test_path_that_still_starts_with_tilde_fails(workdir: str, path: str) -> None:
    """rsync would let the remote shell expand it, unlike the other commands."""
    ssh = FakeRemote(HOME="/home/alice", USER="alice", TILDE="~")
    with pytest.raises(ValueError, match=f"unsupported path '{path}'"):
        resolve_workdir(ssh, workdir)


@pytest.mark.parametrize("workdir", ["/scratch/${WORK}/proj", "$WORK"])
@pytest.mark.parametrize(
    ("env", "reason"), [({}, "WORK is not set"), ({"WORK": ""}, "WORK is empty")]
)
def test_unset_or_empty_variable_fails(
    workdir: str, env: dict[str, str], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        resolve_workdir(FakeRemote(**env), workdir)


@pytest.mark.parametrize("char", sorted(SHELL_SPECIAL))
@pytest.mark.parametrize(("workdir", "name"), [("~/proj", "HOME"), ("$WORK", "WORK")])
def test_shell_special_character_in_value_fails(
    workdir: str, name: str, char: str
) -> None:
    ssh = FakeRemote(**{name: f"/s3cret{char}x"})
    with pytest.raises(ValueError, match=f"value of {name} contains") as excinfo:
        resolve_workdir(ssh, workdir)
    assert repr(char) in str(excinfo.value)
    assert "s3cret" not in str(excinfo.value)


@pytest.mark.parametrize("returncode", [127, 255])
def test_failed_lookup_is_not_reported_as_unset(
    monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    error = SSHError("SSH command failed", returncode=returncode)

    def fail(*args: object) -> CommandResult:
        raise error

    ssh = FakeRemote()
    monkeypatch.setattr(ssh, "run_command", fail)
    with pytest.raises(SSHError) as excinfo:
        resolve_workdir(ssh, "/scratch/$USER")
    assert excinfo.value is error
