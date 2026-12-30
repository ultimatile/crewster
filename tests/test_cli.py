"""CLI command tests"""

import ast
import errno
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer
from cli_assertions import assert_error, assert_no_traceback
from cluster_fixtures import FAKE_CLUSTER
from config_fixtures import CLUSTER_FIELDS, CLUSTER_TOML, EXTRA_KEY_MESSAGE
from rejection_fixtures import (
    PJSTAT_ID_REJECTION_STDERR,
    SACCT_ID_REJECTION_STDERR,
    make_ssh_failure,
)
from typer.testing import CliRunner

from crewster import cli  # register commands
from crewster.config import ClusterConfig, EnvConfig, HpcConfig
from crewster.job import JobStatus
from crewster.main import app
from crewster.ssh import SSHError


def test_help(cli_runner):
    result = cli_runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "HPC job execution support tool" in result.stdout


def test_skill_reference_covers_commands_arguments_and_config(cli_runner):
    """``--skill`` reads Typer's parameter objects, whose attributes change
    between Typer releases; the reference must still render in full"""
    result = cli_runner.invoke(app, ["--skill"])
    assert result.exit_code == 0
    assert "### `crewster job-output`" in result.stdout
    assert "- Argument: `ID` (required)" in result.stdout
    assert "- `--script`, `-s`: Shell script file to submit" in result.stdout
    assert "- `host`: str (required)" in result.stdout


def test_init_command_exists(cli_runner):
    result = cli_runner.invoke(app, ["init", "--help"])
    assert result.exit_code == 0


def test_init_creates_config_file(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    config_path = temp_dir / "crewster.toml"
    assert config_path.exists()
    content = config_path.read_text()
    assert "[cluster]" in content


def test_init_scheduler_default_slurm(cli_runner, temp_dir, monkeypatch):
    """No ``--scheduler`` keeps the Slurm shape (regression guard for default)."""
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert "[slurm.options]" in content
    assert "[pjm" not in content
    assert 'scheduler = "slurm"' in content


def test_init_scheduler_pjm_template(cli_runner, temp_dir, monkeypatch):
    """``--scheduler pjm`` emits a PJM-shaped template."""
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["init", "--scheduler", "pjm"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert "[pjm]" in content
    assert 'scheduler = "pjm"' in content
    assert "[slurm" not in content


def test_init_scheduler_rejects_unknown_value(cli_runner, temp_dir, monkeypatch):
    """typer constrains ``--scheduler`` to known enum values."""
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["init", "--scheduler", "lsf"])
    assert result.exit_code != 0


def _write_xdg(temp_dir, monkeypatch, body: str) -> Path:
    """Place ``body`` at ``$XDG_CONFIG_HOME/crewster/config.toml`` and return it."""
    xdg = temp_dir / "xdg"
    (xdg / "crewster").mkdir(parents=True)
    user_cfg = xdg / "crewster" / "config.toml"
    user_cfg.write_text(body)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    return user_cfg


def test_init_xdg_filter_slurm(cli_runner, temp_dir, monkeypatch):
    """XDG carrying both scheduler sections drops [pjm] under --scheduler slurm."""
    monkeypatch.chdir(temp_dir)
    _write_xdg(
        temp_dir,
        monkeypatch,
        """
[cluster]
host = "myhpc"
workdir = "/scratch/me"

[slurm.options]
partition = "gpu"

[pjm]
options = [["-L", "node=1"]]
""",
    )
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert "[slurm.options]" in content
    assert "[pjm" not in content
    assert 'scheduler = "slurm"' in content


def test_init_xdg_filter_pjm(cli_runner, temp_dir, monkeypatch):
    """Same XDG drops [slurm.*] under --scheduler pjm."""
    monkeypatch.chdir(temp_dir)
    _write_xdg(
        temp_dir,
        monkeypatch,
        """
[cluster]
host = "myhpc"
workdir = "/scratch/me"

[slurm.options]
partition = "gpu"

[pjm]
options = [["-L", "node=1"]]
""",
    )
    result = cli_runner.invoke(app, ["init", "--scheduler", "pjm"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert "[pjm]" in content
    assert "[slurm" not in content
    assert 'scheduler = "pjm"' in content


def test_init_xdg_overrides_cluster_scheduler(cli_runner, temp_dir, monkeypatch):
    """XDG's cluster.scheduler is rewritten to match --scheduler."""
    monkeypatch.chdir(temp_dir)
    _write_xdg(
        temp_dir,
        monkeypatch,
        """
[cluster]
host = "myhpc"
workdir = "/scratch/me"
scheduler = "slurm"

[pjm]
options = [["-L", "node=1"]]
""",
    )
    result = cli_runner.invoke(app, ["init", "--scheduler", "pjm"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert 'scheduler = "pjm"' in content
    assert 'scheduler = "slurm"' not in content


@pytest.mark.parametrize(
    ("body", "expected", "absent"),
    [
        # Unknown keys in the part of the template that init keeps.
        (
            (CLUSTER_TOML + '[custom]\nnote = "x"\n').encode(),
            [f"  custom: {EXTRA_KEY_MESSAGE}"],
            [],
        ),
        (
            (CLUSTER_TOML + '[slurm]\npartition = "gpu"\n').encode(),
            [f"  slurm.partition: {EXTRA_KEY_MESSAGE}"],
            [],
        ),
        # A bare unknown key is reported as unknown, not also as a non-table.
        (
            ("foo = 1\n" + CLUSTER_TOML).encode(),
            [f"  foo: {EXTRA_KEY_MESSAGE}"],
            ["not a table"],
        ),
        # An assignment written as a key is cut.
        (
            (CLUSTER_TOML + '[env]\n"TOKEN=s3cret" = "x"\n').encode(),
            [f"  env.TOKEN=...: {EXTRA_KEY_MESSAGE}"],
            ["s3cret"],
        ),
        # Sections that are not tables, alone and together with an unknown key.
        (b'cluster = "myhpc"\n', ["  cluster: not a table"], []),
        (b'[[slurm]]\npartition = "gpu"\n', ["  slurm: not a table"], []),
        (
            b'sync = 1\n[custom]\nnote = "x"\n',
            [f"  custom: {EXTRA_KEY_MESSAGE}", "  sync: not a table"],
            [],
        ),
        # Templates that cannot be read; None makes the template a directory.
        (b"[cluster]\nhost = \n", ["line 2"], []),
        (b"\xff", ["utf-8"], []),
        (None, ["Is a directory"], []),
    ],
)
def test_init_xdg_rejects_bad_template(
    cli_runner, temp_dir, monkeypatch, body, expected, absent
):
    """A template that cannot be opened, is not UTF-8 or valid TOML, or keeps
    an unknown key or a section that is not a table stops ``init`` before
    ``crewster.toml`` is written, with one error naming the XDG file and every
    problem, and no traceback."""
    monkeypatch.chdir(temp_dir)
    user_cfg = _write_xdg(temp_dir, monkeypatch, "")
    if body is None:
        user_cfg.unlink()
        user_cfg.mkdir()
    else:
        user_cfg.write_bytes(body)
    result = cli_runner.invoke(app, ["init"])
    assert_error(result, f"Error: invalid config {user_cfg}:")
    assert result.stderr.count(str(user_cfg)) == 1
    for text in expected:
        assert text in result.stderr
    for text in absent:
        assert text not in result.stderr
    assert not (temp_dir / "crewster.toml").exists()


def _init_from_xdg(cli_runner, temp_dir, monkeypatch, body: str, *args: str) -> str:
    """Run ``init`` with ``body`` as the XDG template, check that it succeeds,
    and return the ``crewster.toml`` it wrote."""
    monkeypatch.chdir(temp_dir)
    _write_xdg(temp_dir, monkeypatch, body)
    result = cli_runner.invoke(app, ["init", *args])
    assert result.exit_code == 0, result.output
    return (temp_dir / "crewster.toml").read_text()


@pytest.mark.parametrize(
    ("body", "kept"),
    [
        # A missing field: the template is completed per project.
        ('[cluster]\nhost = "myhpc"\n', 'host = "myhpc"'),
        # A known field of the wrong type: left for loading to reject.
        (CLUSTER_TOML + "[env]\nsetup = true\n", "setup = true"),
    ],
)
def test_init_xdg_leaves_other_schema_errors_to_load(
    cli_runner, temp_dir, monkeypatch, body, kept
):
    """Among schema errors, only unknown keys and non-table sections stop
    ``init``; any other is written as is."""
    written = _init_from_xdg(cli_runner, temp_dir, monkeypatch, body)
    assert kept in written


def test_init_xdg_ignores_stray_key_in_inactive_scheduler(
    cli_runner, temp_dir, monkeypatch
):
    """The inactive scheduler's section is dropped before the check, so a
    stray key there does not stop ``init``."""
    body = CLUSTER_TOML + '[pjm]\nrscgrp = "small"\n'
    written = _init_from_xdg(
        cli_runner, temp_dir, monkeypatch, body, "--scheduler", "slurm"
    )
    assert "[pjm" not in written


def test_read_error_detail_cuts_only_named_errors_with_a_reason():
    """Only an OSError that names the file and carries a reason is cut down
    to that reason; any other error is printed whole."""
    named = IsADirectoryError(errno.EISDIR, "Is a directory", "/p/crewster.toml")
    assert cli._read_error_detail(named) == "Is a directory"
    unnamed = OSError(errno.EIO, "Input/output error")
    assert cli._read_error_detail(unnamed) == "[Errno 5] Input/output error"
    no_reason = OSError("custom failure")
    no_reason.filename = "/p/crewster.toml"
    assert cli._read_error_detail(no_reason) == str(no_reason)


def test_init_xdg_only_one_section(cli_runner, temp_dir, monkeypatch):
    """XDG holding only [slurm.*] plus --scheduler pjm degenerates to a valid
    scheduler-less file; load path falls back to PJM defaults without error."""
    monkeypatch.chdir(temp_dir)
    _write_xdg(
        temp_dir,
        monkeypatch,
        """
[cluster]
host = "myhpc"
workdir = "/scratch/me"

[slurm.options]
partition = "gpu"
""",
    )
    result = cli_runner.invoke(app, ["init", "--scheduler", "pjm"])
    assert result.exit_code == 0
    content = (temp_dir / "crewster.toml").read_text()
    assert "[slurm" not in content
    assert "[pjm" not in content
    assert 'scheduler = "pjm"' in content

    from crewster.config import ConfigManager

    loaded = ConfigManager().load_config(temp_dir / "crewster.toml")
    assert loaded.cluster.scheduler == "pjm"
    assert loaded.pjm.options == []
    assert loaded.pjm.submit_options == []


def test_init_xdg_preserves_source_mode(cli_runner, temp_dir, monkeypatch):
    """Restrictive permissions on the XDG file carry over to ``crewster.toml``.

    Guards against silently widening a ``0o600`` user config to ``0o644``
    via the umask of the rewrite ``open(dst, "wb")``.
    """
    import os
    import stat

    monkeypatch.chdir(temp_dir)
    user_cfg = _write_xdg(
        temp_dir,
        monkeypatch,
        """
[cluster]
host = "myhpc"
workdir = "/scratch/me"

[slurm.options]
partition = "gpu"
""",
    )
    os.chmod(user_cfg, 0o600)
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    dst_mode = stat.S_IMODE((temp_dir / "crewster.toml").stat().st_mode)
    assert dst_mode == 0o600


def test_init_xdg_source_not_modified(cli_runner, temp_dir, monkeypatch):
    """Filter merge reads XDG; the source file must remain byte-identical."""
    monkeypatch.chdir(temp_dir)
    body = """
[cluster]
host = "myhpc"
workdir = "/scratch/me"

[slurm.options]
partition = "gpu"

[pjm]
options = [["-L", "node=1"]]
"""
    user_cfg = _write_xdg(temp_dir, monkeypatch, body)
    before = user_cfg.read_text()
    result = cli_runner.invoke(app, ["init", "--scheduler", "pjm"])
    assert result.exit_code == 0
    assert user_cfg.read_text() == before


def _write_config(
    directory: Path, extra: str = "", workdir: str = CLUSTER_FIELDS["workdir"]
) -> Path:
    """Write ``CLUSTER_TOML``, with its workdir replaced by ``workdir``, followed
    by ``extra`` to ``crewster.toml`` in ``directory``, and return the file's
    path."""
    path = directory / "crewster.toml"
    path.write_text(CLUSTER_TOML.replace(CLUSTER_FIELDS["workdir"], workdir) + extra)
    return path


def test_minimal_config_is_not_inlined() -> None:
    """No string in this file repeats the start of ``CLUSTER_TOML``, except
    ``_INVALID_SETUP_TOML``, which needs a ``~`` workdir."""
    head = CLUSTER_TOML.partition("workdir")[0]
    # A head that matches nothing would let the scan below pass on any copy.
    assert head in _INVALID_SETUP_TOML

    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    copies = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and head in node.value
        and node.value != _INVALID_SETUP_TOML
    ]
    assert not copies, f"use _write_config or CLUSTER_TOML instead, at lines {copies}"


def test_sync_command_exists(cli_runner):
    result = cli_runner.invoke(app, ["sync", "--help"])
    assert result.exit_code == 0


def test_sync_requires_config(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["sync"])
    assert_error(result, "Config file not found: crewster.toml")


def test_sync_rejects_push_with_pull(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    result = cli_runner.invoke(app, ["sync", "--push", "--pull"])
    assert_error(result, "Error: cannot use --push and --pull together")


_SSH_FAILED = (
    "Error: SSH connection failed. "
    "Please check your SSH config and run 'crewster sync' again."
)


@pytest.mark.parametrize(
    ("args", "rsync_codes", "errors"),
    [
        (["--push"], [255], [_SSH_FAILED]),
        (["--pull"], [23], ["Error: rsync failed with exit code 23"]),
        ([], [255, 23], [_SSH_FAILED, "Error: rsync failed with exit code 23"]),
        ([], [0, 12], ["Error: rsync failed with exit code 12"]),
    ],
    ids=["push-ssh", "pull-rsync", "both", "pull-of-both"],
)
def test_sync_reports_each_failed_direction(
    cli_runner, temp_dir, monkeypatch, args, rsync_codes, errors
):
    """Every failed direction gets its own error line on stderr, while the
    progress lines stay on stdout."""
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    codes = iter(rsync_codes)

    def fake_run(cmd, **kwargs):
        # The other command is the ssh check for the remote directory.
        returncode = next(codes) if cmd[0] == "rsync" else 0
        return MagicMock(returncode=returncode, stdout="", stderr="")

    with patch("subprocess.run", fake_run):
        result = cli_runner.invoke(app, ["sync", *args])

    assert result.exit_code == 1
    assert result.stderr.splitlines() == errors
    assert "Error:" not in result.stdout
    assert "==> Pu" in result.stdout


def _run_process(
    cwd: Path, *args: str, redirect: str = "", path: str | None = None, **streams
) -> subprocess.CompletedProcess[str]:
    """Run ``crewster`` with ``args`` as a real process in ``cwd``, with the
    shell redirection ``redirect`` applied and ``path`` put first on ``PATH``.

    ``CliRunner`` replaces stdout and stderr, so only a real process shows how
    they are buffered or what happens when one is closed. ``PYTHONUNBUFFERED``
    would turn the buffering off.
    """
    env = dict(os.environ)
    env.pop("PYTHONUNBUFFERED", None)
    if path is not None:
        env["PATH"] = f"{path}{os.pathsep}{env['PATH']}"
    crewster = [sys.executable, "-c", "from crewster.main import main; main()"]
    return subprocess.run(
        ["/bin/sh", "-c", f'exec "$@" {redirect}', "sh", *crewster, *args],
        cwd=cwd,
        env=env,
        text=True,
        check=False,
        **streams,
    )


def _run_failing_sync(
    temp_dir: Path, redirect: str = "", **streams
) -> subprocess.CompletedProcess[str]:
    """Run ``crewster sync --push`` as a real process whose ``rsync`` exits 23."""
    _write_config(temp_dir)
    bin_dir = temp_dir / "bin"
    bin_dir.mkdir()
    for name, code in (("ssh", 0), ("rsync", 23)):
        script = bin_dir / name
        script.write_text(f"#!/bin/sh\nexit {code}\n")
        script.chmod(0o755)
    return _run_process(
        temp_dir, "sync", "--push", redirect=redirect, path=str(bin_dir), **streams
    )


def test_error_follows_progress_when_streams_share_a_file(temp_dir):
    """``crewster sync > log 2>&1`` records the error after the progress line
    printed before it."""
    log = temp_dir / "log"
    with open(log, "wb") as f:
        proc = _run_failing_sync(temp_dir, stdout=f, stderr=subprocess.STDOUT)
    assert proc.returncode == 1
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("==> Push")
    assert lines[1:] == ["Error: rsync failed with exit code 23"]


def test_error_printed_when_stdout_reader_is_gone(temp_dir):
    """The error reaches stderr even when stdout is a pipe nobody reads."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        proc = _run_failing_sync(temp_dir, stdout=write_end, stderr=subprocess.PIPE)
    finally:
        os.close(write_end)
    assert proc.returncode == 1
    assert "Error: rsync failed with exit code 23" in proc.stderr


def test_error_stays_off_stdout_when_stderr_is_closed(temp_dir):
    proc = _run_failing_sync(temp_dir, redirect="2>&-", stdout=subprocess.PIPE)
    assert proc.returncode == 1
    assert proc.stdout.startswith("==> Push")
    assert "Error:" not in proc.stdout


def test_legacy_warning_stays_off_stdout_when_stderr_is_closed(temp_dir):
    (temp_dir / "hpc.toml").write_text(CLUSTER_TOML)
    proc = _run_process(temp_dir, "list", redirect="2>&-", stdout=subprocess.PIPE)
    assert proc.returncode == 0
    assert proc.stdout == "No runs found.\n"


def test_submit_command_exists(cli_runner):
    result = cli_runner.invoke(app, ["submit", "--help"])
    assert result.exit_code == 0


def test_submit_requires_config(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    result = cli_runner.invoke(app, ["submit", "python train.py"])
    assert result.exit_code != 0


@pytest.mark.parametrize("command", ["exec", "submit"])
def test_requires_cmd_or_script(cli_runner, temp_dir, monkeypatch, command):
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    result = cli_runner.invoke(app, [command])
    assert_error(result, "Error: provide a command or --script")


@pytest.mark.parametrize("command", ["exec", "submit"])
def test_script_not_found(cli_runner, temp_dir, monkeypatch, command):
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    result = cli_runner.invoke(app, [command, "--script", "nonexistent.sh"])
    assert_error(result, "Script not found: nonexistent.sh")


def test_exec_skips_job_scoped_setup(cli_runner, temp_dir, monkeypatch):
    """`exec` runs items scoped `exec` or `both` and skips `on = "job"` ones,
    in the order set -e → cd → setup → user command."""
    monkeypatch.chdir(temp_dir)
    _write_config(
        temp_dir,
        "[env]\nsetup = [\n"
        "  {module = 'jobonly', on = 'job'},\n"
        "  {module = 'execonly', on = 'exec'},\n"
        "  {module = 'shared'},\n"
        "]\n",
    )
    scripts: list[str] = []

    def capture(self, script_text):
        scripts.append(script_text)
        return 0

    with patch("crewster.ssh.SSHManager.run_script", capture):
        result = cli_runner.invoke(app, ["exec", "hostname"])

    assert result.exit_code == 0, result.output
    assert scripts == [
        "set -e\ncd /remote/proj\nmodule load execonly\nmodule load shared\nhostname"
    ]


def test_exec_enters_a_relative_workdir_through_cd_command(
    cli_runner: CliRunner, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir, workdir="proj")
    with patch("crewster.ssh.SSHManager.run_script", return_value=0) as run_script:
        result = cli_runner.invoke(app, ["exec", "hostname"])
    assert result.exit_code == 0, result.output
    run_script.assert_called_once_with("set -e\ncd ./proj\nhostname")


_INVALID_SETUP_TOML = (
    "[cluster]\nhost = 'test'\nworkdir = '~/proj'\n"
    "[env]\nsetup = [{module = 'gcc', on = 'jobs'}]\n"
)


def _fail_if_called(*args, **kwargs):
    raise AssertionError("SSH must not be used when [env].setup is invalid")


@pytest.mark.parametrize("argv", [["exec", "hostname"], ["submit", "hostname"]])
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_INVALID_SETUP_TOML, "Setup item #1: 'on' must be one of"),
        (
            CLUSTER_TOML
            + "[env]\nsetup = [{exports = {TOKEN = 's3cret'}, on = 'job'}]\n",
            "Setup item #1 ('exports'): a table value is only allowed for 'export'",
        ),
    ],
)
def test_invalid_setup_fails_before_ssh_or_run_creation(
    cli_runner, temp_dir, monkeypatch, argv, body, expected
):
    """An invalid setup list is reported as a one-line error that does not print
    export values, and exit 1, with no SSH round trip (the `~` workdir of
    ``_INVALID_SETUP_TOML`` would otherwise trigger one) and no local run
    directory."""
    monkeypatch.chdir(temp_dir)
    (temp_dir / "crewster.toml").write_text(body)

    with (
        patch("crewster.ssh.SSHManager.run_command", _fail_if_called),
        patch("crewster.ssh.SSHManager.run_script", _fail_if_called),
    ):
        result = cli_runner.invoke(app, argv)

    assert_error(result, f"Error: invalid [env].setup: {expected}")
    assert "s3cret" not in result.stderr
    assert not (temp_dir / ".crewster").exists()


@pytest.mark.parametrize("argv", [["exec", "hostname"], ["submit", "hostname"]])
@pytest.mark.parametrize(
    ("setup", "location"),
    [
        ('{"TOKEN=s3cret" = 1}', "env.setup.0.TOKEN=....str: "),
        ('{export = {"TOKEN=s3cret" = 1}}', "env.setup.0.export.str: "),
    ],
)
def test_schema_error_cuts_assignment_in_name(
    cli_runner, temp_dir, monkeypatch, argv, setup, location
):
    output = _config_load_failure(
        cli_runner,
        temp_dir,
        monkeypatch,
        CLUSTER_TOML + f"[env]\nsetup = [{setup}]\n",
        argv,
    )
    assert location in output
    assert "TOKEN=..." in output
    assert "s3cret" not in output


def test_traceback_does_not_print_config_values(temp_dir):
    """An uncaught error, here a failing ``ssh``, prints a traceback without the
    loaded config. Typer 0.23 and later leave local variables out by default, so
    only an older release shows whether crewster turns them off."""
    _write_config(temp_dir, "[env]\nsetup = [{export = {TOKEN = 's3cret'}}]\n")
    ssh = temp_dir / "ssh"
    ssh.write_text("#!/bin/sh\nexit 255\n")
    ssh.chmod(0o755)
    result = _run_process(
        temp_dir, "submit", "hostname", path=str(temp_dir), capture_output=True
    )
    assert result.returncode == 1
    assert "SSH command failed (exit 255)" in result.stderr
    assert "s3cret" not in result.stdout + result.stderr


def test_setup_error_leaves_stdout_empty(capsys):
    config = HpcConfig(
        cluster=ClusterConfig(host="test", workdir="/remote/proj"),
        env=EnvConfig(setup=[{"exports": {"TOKEN": "s3cret"}, "on": "job"}]),
    )
    with pytest.raises(typer.Exit):
        cli._setup_commands_or_exit(config, "exec")
    out, err = capsys.readouterr()
    assert out == ""
    assert "Error: invalid [env].setup" in err


def test_schema_error_leaves_stdout_empty(temp_dir, capsys):
    path = _write_config(temp_dir, "[env]\nsetup = [{module = 'gcc', on = true}]\n")
    with pytest.raises(typer.Exit):
        cli._load_config(path, None)
    out, err = capsys.readouterr()
    assert out == ""
    assert "Error: invalid config" in err


def _config_load_failure(
    cli_runner, temp_dir, monkeypatch, body: str | bytes | None, argv
) -> str:
    """Run ``argv`` against a crewster.toml holding ``body`` (a directory for
    ``None``), check that config loading reports it as an error with exit 1
    and no traceback, and return its stderr."""
    monkeypatch.chdir(temp_dir)
    config_path = temp_dir / "crewster.toml"
    if body is None:
        config_path.mkdir()
    elif isinstance(body, bytes):
        config_path.write_bytes(body)
    else:
        config_path.write_text(body)
    result = cli_runner.invoke(app, argv)
    assert_error(result, "Error: invalid config")
    return result.stderr


@pytest.mark.parametrize("argv", [["exec", "hostname"], ["status", "123"]])
def test_schema_invalid_config_reported_without_traceback(
    cli_runner, temp_dir, monkeypatch, argv
):
    """A value the config schema rejects (a boolean `on`, a non-string export
    value) is reported by config loading as an error with exit 1, both for a
    command that renders setup and for one that does not, without echoing the
    values of the offending table."""
    output = _config_load_failure(
        cli_runner,
        temp_dir,
        monkeypatch,
        CLUSTER_TOML + "[env]\nsetup = [\n"
        "  {module = 'gcc', on = true},\n"
        "  {export = {TOKEN = 's3cret', N = 1}},\n"
        "]\n",
        argv,
    )
    assert "  env.setup.0.on" in output
    assert "  env.setup.1.export" in output
    assert "  env.setup.0.on.str: Input should be a valid string" in output
    assert "s3cret" not in output


def test_unknown_config_key_reported_without_traceback(
    cli_runner, temp_dir, monkeypatch
):
    """A misspelled key fails config loading at its location, and the value
    of a stray key is not echoed."""
    output = _config_load_failure(
        cli_runner,
        temp_dir,
        monkeypatch,
        CLUSTER_TOML + "shceduler = 'pjm'\ntoken = 'SECRETVAL'\n",
        ["list"],
    )
    assert f"  cluster.shceduler: {EXTRA_KEY_MESSAGE}" in output
    assert f"  cluster.token: {EXTRA_KEY_MESSAGE}" in output
    assert "SECRETVAL" not in output


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("[cluster]\nhost = \n", "line 2"),  # not valid TOML
        (b"\xff", "utf-8"),  # not UTF-8
        (None, "Is a directory"),  # cannot be read
        ("[env]\nsetup = []\n", "  cluster: Field required"),  # no [cluster]
    ],
)
def test_unloadable_config_reported_without_traceback(
    cli_runner, temp_dir, monkeypatch, body, expected
):
    """The reason follows a header that names the file once."""
    output = _config_load_failure(cli_runner, temp_dir, monkeypatch, body, ["list"])
    assert expected in output
    assert output.count("crewster.toml") == 1


def test_render_time_setup_error_does_not_block_commands_that_skip_setup(
    cli_runner, temp_dir, monkeypatch
):
    """[env].setup is validated when it is rendered, so a setup error that the
    schema accepts (``on = "jobs"``) does not stop a command that never renders
    setup, such as ``list``."""
    monkeypatch.chdir(temp_dir)
    (temp_dir / "crewster.toml").write_text(_INVALID_SETUP_TOML)
    result = cli_runner.invoke(app, ["list"])
    assert result.exit_code == 0, result.output
    assert_no_traceback(result)


def test_status_command_exists(cli_runner):
    result = cli_runner.invoke(app, ["status", "--help"])
    assert result.exit_code == 0


def test_status_prints_sacct_fields_for_terminal_job(cli_runner, temp_dir, monkeypatch):
    """Terminal Slurm jobs show ExitCode/Elapsed/MaxRSS/ReqMem in addition to state."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345678",
                state="OUT_OF_MEMORY",
                exit_code="0:125",
                elapsed="00:01:23",
                max_rss="1024K",
                req_mem="16Gn",
            )
        ]
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: OUT_OF_MEMORY" in result.stdout
    assert "ExitCode: 0:125" in result.stdout
    assert "Elapsed:  00:01:23" in result.stdout
    assert "MaxRSS:   1024K" in result.stdout
    assert "ReqMem:   16Gn" in result.stdout


def test_status_omits_sacct_fields_for_running_job(cli_runner, temp_dir, monkeypatch):
    """Running jobs print only the state line; runtime fields are not yet meaningful."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345678",
                state="RUNNING",
                exit_code="0:0",
                elapsed="00:00:30",
                max_rss="",
                req_mem="16Gn",
            )
        ]
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: RUNNING" in result.stdout
    assert "ExitCode" not in result.stdout
    assert "Elapsed" not in result.stdout


def test_status_falls_back_when_detail_unavailable(cli_runner, temp_dir, monkeypatch):
    """PJM (and not-yet-recorded jobs) fall back to the single-line display."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = None
        instance.get_job_status.return_value = JobStatus.PENDING
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: PENDING" in result.stdout
    assert "ExitCode" not in result.stdout


def test_status_prints_friendly_message_when_status_unavailable(
    cli_runner, temp_dir, monkeypatch
):
    """For a known run, SchedulerError on the fallback ``get_job_status``
    becomes a friendly "status unavailable yet" line instead of an SSHError
    stack: run metadata proves the job was submitted, so the absence is
    accounting lag, not a bad id."""
    from crewster.scheduler import SchedulerError

    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = None
        instance.get_job_status.side_effect = SchedulerError(
            "sacct returned no data row"
        )
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: status unavailable yet" in result.stdout
    assert "scheduler accounting not ready" in result.stdout


@pytest.mark.parametrize("detail", [[], None], ids=["no-row", "unsupported"])
def test_status_unknown_id_with_no_scheduler_data_reports_run_not_found(
    cli_runner, temp_dir, monkeypatch, detail
):
    """An id that misses both lookups — no local run metadata AND no scheduler
    data — is reported as a metadata miss with the project-root hint, matching
    job-output/wait: run metadata lives under the project root used at submit
    time, so a wrong --project-dir/--config produces exactly this double miss,
    which the previous accounting-lag message misdirected. Covers both detail
    shapes that reach the fallback: [] (sacct has no row) and None (scheduler
    exposes no detail source, e.g. PJM)."""
    from crewster.scheduler import SchedulerError

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = detail
        instance.get_job_status.side_effect = SchedulerError(
            "sacct returned no data row"
        )
        result = cli_runner.invoke(app, ["status", "nonexistent"])

    assert_error(result, "Run not found: nonexistent")
    # With no runs recorded, the project-root hint fires.
    assert "no runs recorded" in result.stderr
    assert "status unavailable yet" not in result.stdout


def test_status_unknown_id_with_existing_runs_omits_root_hint(
    cli_runner, temp_dir, monkeypatch
):
    """With unrelated run metadata present, a both-lookups miss points at the
    id itself, not a project-root mismatch, so the hint is suppressed."""
    from crewster.scheduler import SchedulerError

    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = []
        instance.get_job_status.side_effect = SchedulerError(
            "sacct returned no data row"
        )
        result = cli_runner.invoke(app, ["status", "unknown-id"])

    assert_error(result, "Run not found: unknown-id")
    assert "no runs recorded" not in result.stderr


@pytest.mark.parametrize(
    ("scheduler", "rejection_stderr"),
    [
        ("slurm", SACCT_ID_REJECTION_STDERR),
        ("pjm", PJSTAT_ID_REJECTION_STDERR),
    ],
)
def test_status_scheduler_rejected_id_reports_run_not_found(
    cli_runner, temp_dir, monkeypatch, scheduler, rejection_stderr
):
    """A run-id-shaped argument with no local metadata reaches the scheduler,
    which rejects the non-numeric id with a non-zero exit
    (https://github.com/ultimatile/crewster/issues/50). That rejection must
    funnel into the same Run-not-found report as a numeric double miss — from
    a single scheduler query, not a classify-then-requery replay — and not
    escape as an SSHError traceback. Mocks at the SSHManager layer with the
    stderr recorded on real clusters — JobManager-level mocks replace the
    error-raising layer entirely and cannot pin this path."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init", "--scheduler", scheduler])

    calls: list[str] = []

    def reject(self, cmd, args=None, input_text=None):
        calls.append(cmd)
        raise make_ssh_failure(rejection_stderr, cmd=cmd)

    with patch("crewster.ssh.SSHManager.run_command", reject):
        result = cli_runner.invoke(app, ["status", "r1"])

    assert_error(result, "Run not found: r1")
    assert "no runs recorded" in result.stderr
    # The rejection is classified at its first observation; a second SSH
    # round-trip would both waste time and risk a transport flake turning
    # an already-classified rejection back into a traceback.
    assert len(calls) == 1


def test_status_known_run_with_rejected_job_id_reports_rejection(
    cli_runner, temp_dir, monkeypatch
):
    """When run metadata exists but its recorded job id is rejected by the
    scheduler (stale or corrupt metadata), the deterministic rejection must
    not masquerade as transient accounting lag — the user would retry
    forever. Report the rejection and exit non-zero."""
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    def reject(self, cmd, args=None, input_text=None):
        raise make_ssh_failure(SACCT_ID_REJECTION_STDERR, cmd=cmd)

    with patch("crewster.ssh.SSHManager.run_command", reject):
        result = cli_runner.invoke(app, ["status", "r1"])

    assert_error(result, "rejected this job id")
    assert "status unavailable yet" not in result.stdout


def test_status_transport_failure_still_raises(cli_runner, temp_dir, monkeypatch):
    """A non-rejection SSH failure (transport outage) must stay visible as an
    SSHError rather than being misreported as a missing run."""
    from crewster.ssh import SSHError

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    def outage(self, cmd, args=None, input_text=None):
        raise SSHError(
            f"SSH command failed (exit 255): {cmd}",
            stderr="ssh: connect to host cluster port 22: Connection refused\n",
        )

    with patch("crewster.ssh.SSHManager.run_command", outage):
        result = cli_runner.invoke(app, ["status", "r1"])

    assert isinstance(result.exception, SSHError)


def test_status_normalizes_decorated_cancelled_state(cli_runner, temp_dir, monkeypatch):
    """``CANCELLED+`` and ``CANCELLED by 12345`` should still trigger detail rendering."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345678",
                state="CANCELLED by 12345",
                exit_code="0:15",
                elapsed="00:00:42",
                max_rss="",
                req_mem="8Gn",
            )
        ]
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: CANCELLED by 12345" in result.stdout
    assert "ExitCode: 0:15" in result.stdout
    assert "MaxRSS:   -" in result.stdout


def test_status_array_job_aggregate_line_by_default(cli_runner, temp_dir, monkeypatch):
    """Issue #16: a multi-task array surfaces mixed outcomes via an aggregate
    line by default, never collapsing to the first task's state. No per-task
    accounting fields without --detail tasks."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345_0",
                state="COMPLETED",
                exit_code="0:0",
                elapsed="00:01:00",
                max_rss="1024K",
                req_mem="16Gn",
            ),
            JobDetail(
                job_id="12345_1",
                state="COMPLETED",
                exit_code="0:0",
                elapsed="00:01:00",
                max_rss="1024K",
                req_mem="16Gn",
            ),
            JobDetail(
                job_id="12345_2",
                state="OUT_OF_MEMORY",
                exit_code="0:125",
                elapsed="00:00:30",
                max_rss="2048K",
                req_mem="16Gn",
            ),
        ]
        result = cli_runner.invoke(app, ["status", "12345"])

    assert result.exit_code == 0
    assert "Job 12345: 3 tasks (2 COMPLETED, 1 OUT_OF_MEMORY)" in result.stdout
    # No per-task drill-down in the default (summary) mode.
    assert "12345_2:" not in result.stdout
    assert "ExitCode" not in result.stdout


def test_status_array_job_per_task_blocks_with_detail_tasks(
    cli_runner, temp_dir, monkeypatch
):
    """--detail tasks adds one accounting block per task, labeled by the
    canonical JobID, with terminal fields shown per task."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345_0",
                state="COMPLETED",
                exit_code="0:0",
                elapsed="00:01:00",
                max_rss="1024K",
                req_mem="16Gn",
            ),
            JobDetail(
                job_id="12345_1",
                state="OUT_OF_MEMORY",
                exit_code="0:125",
                elapsed="00:00:30",
                max_rss="2048K",
                req_mem="16Gn",
            ),
        ]
        result = cli_runner.invoke(app, ["status", "12345", "--detail", "tasks"])

    assert result.exit_code == 0
    assert "Job 12345: 2 tasks (1 COMPLETED, 1 OUT_OF_MEMORY)" in result.stdout
    assert "12345_0: COMPLETED" in result.stdout
    assert "12345_1: OUT_OF_MEMORY" in result.stdout
    # Per-task accounting for each terminal task.
    assert "MaxRSS:   1024K" in result.stdout
    assert "MaxRSS:   2048K" in result.stdout


def test_status_array_aggregate_groups_normalized_states(
    cli_runner, temp_dir, monkeypatch
):
    """Decorated Slurm states (CANCELLED+ / CANCELLED by <uid>) must collapse
    into one aggregate bucket rather than fragmenting the breakdown."""
    from crewster.scheduler import JobDetail

    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = [
            JobDetail(
                job_id="12345_0",
                state="CANCELLED+",
                exit_code="0:15",
                elapsed="00:00:03",
                max_rss="",
                req_mem="8Gn",
            ),
            JobDetail(
                job_id="12345_1",
                state="CANCELLED by 4011",
                exit_code="0:15",
                elapsed="00:00:03",
                max_rss="",
                req_mem="8Gn",
            ),
            JobDetail(
                job_id="12345_2",
                state="COMPLETED",
                exit_code="0:0",
                elapsed="00:01:00",
                max_rss="1024K",
                req_mem="8Gn",
            ),
        ]
        result = cli_runner.invoke(app, ["status", "12345"])

    assert result.exit_code == 0
    assert "Job 12345: 3 tasks (2 CANCELLED, 1 COMPLETED)" in result.stdout


def test_status_empty_detail_list_falls_back(cli_runner, temp_dir, monkeypatch):
    """An empty detail list (supported scheduler, no row yet) falls back to the
    single-line status display, same as the None (unsupported) case."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = []
        instance.get_job_status.return_value = JobStatus.PENDING
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert "Job 12345678: PENDING" in result.stdout


_FINAL_STATES_OTHER_THAN_COMPLETED = pytest.mark.parametrize(
    ("status", "message"),
    [
        (JobStatus.FAILED, "Job finished: FAILED"),
        (JobStatus.CANCELLED, "Job finished: CANCELLED"),
        (JobStatus.TIMEOUT, "Job finished: TIMEOUT"),
        (JobStatus.UNKNOWN, "final state unknown"),
    ],
)


@_FINAL_STATES_OTHER_THAN_COMPLETED
def test_wait_reports_final_state_and_exits_nonzero(
    cli_runner, temp_dir, monkeypatch, status, message
):
    """Any final state other than COMPLETED makes ``wait`` exit non-zero, but it
    is the command's output, so it stays on stdout. That includes
    JobStatus.UNKNOWN, which wait_for_job returns when it exhausts its retry
    budget (https://github.com/ultimatile/crewster/issues/24)."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    run = MagicMock()
    run.run_id = "test_run"
    run.job_id = "12345678"

    with (
        patch("crewster.cli.JobManager") as MockJobManager,
        patch("crewster.cli.RunManager") as MockRunManager,
    ):
        MockRunManager.return_value.load_run_meta.return_value = run
        MockJobManager.return_value.wait_for_job.return_value = status
        result = cli_runner.invoke(app, ["wait", "test_run"])

    assert result.exit_code == 1
    assert message in result.stdout
    assert result.stderr == ""
    assert run.status == status.value.lower()


@_FINAL_STATES_OTHER_THAN_COMPLETED
def test_submit_wait_reports_final_state_and_exits_nonzero(
    cli_runner, temp_dir, monkeypatch, status, message
):
    """The submit ``--wait`` path reports the final state like the standalone
    ``wait`` command."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.submit_run.return_value = "12345678"
        instance.wait_for_job.return_value = status
        result = cli_runner.invoke(app, ["submit", "python train.py", "--wait"])

    assert result.exit_code == 1
    assert message in result.stdout
    assert result.stderr == ""


def test_submit_warns_of_uncommitted_changes_on_stdout(
    cli_runner, temp_dir, monkeypatch
):
    """The warning qualifies the ``Git commit:`` line, so both stay on the same
    stream and a saved stdout keeps them together."""
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)

    with (
        patch("crewster.cli.JobManager") as MockJobManager,
        patch("crewster.cli.SyncManager") as MockSyncManager,
    ):
        MockJobManager.return_value.submit_run.return_value = "12345678"
        MockSyncManager.return_value.get_git_commit.return_value = "abc1234"
        MockSyncManager.return_value.has_uncommitted_changes.return_value = True
        result = cli_runner.invoke(app, ["submit", "hostname"])

    assert result.exit_code == 0
    assert "Warning: uncommitted changes detected" in result.stdout
    assert "Git commit: abc1234" in result.stdout
    assert result.stderr == ""


# In the next three tests only the named file exists, so ``sync`` succeeds only
# if it loaded that file.


def test_config_option(cli_runner, temp_dir, monkeypatch):
    """Test --config option loads specified config file"""
    monkeypatch.chdir(temp_dir)
    custom_config = temp_dir / "custom.toml"
    custom_config.write_text(CLUSTER_TOML)
    result, _ = _sync_rsync_args(cli_runner, ["sync", "--config", str(custom_config)])
    assert result.exit_code == 0, result.output


def test_config_env_var(cli_runner, temp_dir, monkeypatch):
    """Test CREWSTER_CONFIG environment variable"""
    monkeypatch.chdir(temp_dir)
    custom_config = temp_dir / "env.toml"
    custom_config.write_text(CLUSTER_TOML)
    monkeypatch.setenv("CREWSTER_CONFIG", str(custom_config))
    result, _ = _sync_rsync_args(cli_runner, ["sync"])
    assert result.exit_code == 0, result.output


def test_config_option_overrides_env(cli_runner, temp_dir, monkeypatch):
    """Test --config takes precedence over CREWSTER_CONFIG"""
    monkeypatch.chdir(temp_dir)
    opt_config = temp_dir / "opt.toml"
    opt_config.write_text(CLUSTER_TOML)
    monkeypatch.setenv("CREWSTER_CONFIG", "nonexistent.toml")
    result, _ = _sync_rsync_args(cli_runner, ["sync", "--config", str(opt_config)])
    assert result.exit_code == 0, result.output


# --- Config-resolution fallback contract (crewster.toml <- legacy hpc.toml) ---
# The deprecation warning must fire ONLY on the implicit legacy paths
# ($HPC_CONFIG, hpc.toml discovery); an explicit --config never warns.


def test_resolve_crewster_env_wins_over_legacy(temp_dir, monkeypatch, capsys):
    """$CREWSTER_CONFIG beats $HPC_CONFIG and emits no deprecation warning."""
    monkeypatch.chdir(temp_dir)
    monkeypatch.setenv("CREWSTER_CONFIG", "/new/crewster.toml")
    monkeypatch.setenv("HPC_CONFIG", "/old/hpc.toml")
    path, explicit = cli._resolve_config_path(None)
    assert path == Path("/new/crewster.toml")
    assert explicit
    assert capsys.readouterr().err == ""


def test_resolve_legacy_env_warns(temp_dir, monkeypatch, capsys):
    """A lone $HPC_CONFIG is honored but warns on stderr."""
    monkeypatch.chdir(temp_dir)
    monkeypatch.setenv("HPC_CONFIG", "/old/hpc.toml")
    path, explicit = cli._resolve_config_path(None)
    assert path == Path("/old/hpc.toml")
    assert explicit
    assert "HPC_CONFIG" in capsys.readouterr().err


@pytest.mark.parametrize("terminal", [True, False])
def test_legacy_warning_is_yellow_only_on_a_terminal(
    cli_runner, temp_dir, monkeypatch, terminal
):
    monkeypatch.chdir(temp_dir)
    (temp_dir / "hpc.toml").write_text(CLUSTER_TOML)
    # ``color=True`` makes the runner keep color codes, as a terminal does.
    result = cli_runner.invoke(app, ["list"], color=terminal)
    assert result.exit_code == 0
    assert "uses the legacy name 'hpc.toml'" in result.stderr
    assert ("\033[33mWarning: " in result.stderr) == terminal
    assert ("\033" in result.stderr) == terminal


def test_resolve_explicit_config_never_warns(temp_dir, monkeypatch, capsys):
    """An explicit --config path is used verbatim and never warns,
    even when its basename is the legacy hpc.toml."""
    monkeypatch.chdir(temp_dir)
    legacy = temp_dir / "hpc.toml"
    path, explicit = cli._resolve_config_path(legacy)
    assert path == legacy
    assert explicit
    assert capsys.readouterr().err == ""


def test_resolve_walk_up_crewster_no_warn(temp_dir, monkeypatch, capsys):
    """Walk-up discovery of crewster.toml emits no warning."""
    (temp_dir / "crewster.toml").write_text("x")
    monkeypatch.chdir(temp_dir)
    path, explicit = cli._resolve_config_path(None)
    assert path == (temp_dir / "crewster.toml").resolve()
    assert not explicit
    assert capsys.readouterr().err == ""


def test_resolve_walk_up_legacy_warns(temp_dir, monkeypatch, capsys):
    """Walk-up discovery falling back to hpc.toml warns on stderr."""
    (temp_dir / "hpc.toml").write_text("x")
    monkeypatch.chdir(temp_dir)
    path, explicit = cli._resolve_config_path(None)
    assert path == (temp_dir / "hpc.toml").resolve()
    assert not explicit
    assert "hpc.toml" in capsys.readouterr().err


def test_resolve_crewster_wins_same_dir(temp_dir, monkeypatch, capsys):
    """When both names sit in one directory, crewster.toml wins silently."""
    (temp_dir / "crewster.toml").write_text("x")
    (temp_dir / "hpc.toml").write_text("x")
    monkeypatch.chdir(temp_dir)
    path, explicit = cli._resolve_config_path(None)
    assert path == (temp_dir / "crewster.toml").resolve()
    assert not explicit
    assert capsys.readouterr().err == ""


def test_resolve_nearest_legacy_beats_ancestor_crewster(temp_dir, monkeypatch, capsys):
    """A nearer hpc.toml is used even when an ancestor holds crewster.toml
    (nearest-config-wins regression guard)."""
    (temp_dir / "crewster.toml").write_text("x")
    child = temp_dir / "sub"
    child.mkdir()
    (child / "hpc.toml").write_text("x")
    monkeypatch.chdir(child)
    path, explicit = cli._resolve_config_path(None)
    assert path == (child / "hpc.toml").resolve()
    assert not explicit
    assert "hpc.toml" in capsys.readouterr().err


def test_init_with_legacy_env_writes_crewster(cli_runner, temp_dir, monkeypatch):
    """``crewster init`` writes crewster.toml in CWD even when $HPC_CONFIG is set,
    never resolving to or creating the legacy file."""
    monkeypatch.chdir(temp_dir)
    monkeypatch.setenv("HPC_CONFIG", str(temp_dir / "legacy" / "hpc.toml"))
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (temp_dir / "crewster.toml").exists()
    assert not (temp_dir / "legacy" / "hpc.toml").exists()


def test_walk_up_finds_config(cli_runner, temp_dir, monkeypatch):
    """Walk-up discovery finds crewster.toml in parent directory"""
    _write_config(temp_dir)
    child = temp_dir / "runs" / "bench1"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    result, _ = _sync_rsync_args(cli_runner, ["sync"])
    assert result.exit_code == 0
    assert "Config file not found" not in result.stderr


def test_sync_uses_project_root(cli_runner, temp_dir, monkeypatch):
    """sync uses project root (crewster.toml location) as local path, not CWD"""
    _write_config(temp_dir)
    child = temp_dir / "runs" / "bench1"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    _, call_args = _sync_rsync_args(cli_runner, ["sync"])
    # rsync should use project root, not the child directory
    assert any(str(temp_dir.resolve()) in str(a) for a in call_args)
    # Should NOT contain the child subpath as the source
    assert not any(str(child) in str(a) for a in call_args)


def _project_dir_layout(temp_dir) -> tuple[Path, Path]:
    """Config outside the working tree: config in ``configs/``, work in
    ``project/``. Returns (config file, project dir)."""
    config_dir = temp_dir / "configs"
    config_dir.mkdir()
    config = _write_config(config_dir)
    project = temp_dir / "project"
    project.mkdir()
    return config, project


def _sync_rsync_args(cli_runner, args):
    """Invoke ``sync`` with subprocess mocked out; return (result, argv).

    ``argv`` flattens every ``subprocess.run`` invocation (remote-dir check,
    push rsync, pull rsync), so path assertions cover both sync directions
    rather than just the final call.
    """
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        result = cli_runner.invoke(app, args)
        call_args = [arg for call in mock_run.call_args_list for arg in call[0][0]]
    return result, call_args


def _assert_sync_stops_before_remote(cli_runner, args: list[str], message: str) -> None:
    """``sync`` with ``args`` exits 1 with ``message`` on stderr, and runs neither
    ssh nor rsync."""
    result, call_args = _sync_rsync_args(cli_runner, ["sync", *args])
    assert_error(result, message)
    assert call_args == []


def test_sync_project_dir_overrides_local_root(cli_runner, temp_dir, monkeypatch):
    """--project-dir makes sync use the override as the rsync local root,
    not the config file's parent directory"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.chdir(project)
    result, call_args = _sync_rsync_args(
        cli_runner, ["sync", "--config", str(config), "--project-dir", str(project)]
    )
    assert result.exit_code == 0
    assert any(str(project.resolve()) in str(a) for a in call_args)
    assert not any(str(config.parent.resolve()) in str(a) for a in call_args)


def _missing_path(temp_dir) -> Path:
    return temp_dir / "missing"


def _file_path(temp_dir) -> Path:
    not_a_dir = temp_dir / "not_a_dir"
    not_a_dir.write_text("")
    return not_a_dir


@pytest.mark.parametrize(
    "make_bad_path", [_missing_path, _file_path], ids=["missing", "file"]
)
def test_project_dir_invalid_path_errors(
    cli_runner, temp_dir, monkeypatch, make_bad_path
):
    """A --project-dir path that is missing or not a directory exits 1"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.chdir(project)
    _assert_sync_stops_before_remote(
        cli_runner,
        ["--config", str(config), "--project-dir", str(make_bad_path(temp_dir))],
        "Project directory not found or not a directory",
    )


def test_project_dir_requires_explicit_config(cli_runner, temp_dir, monkeypatch):
    """--project-dir without --config / $CREWSTER_CONFIG exits 1 instead of
    pairing the override with a walk-up-discovered config"""
    config, project = _project_dir_layout(temp_dir)
    # A stray config above CWD that walk-up discovery would latch onto.
    (temp_dir / "crewster.toml").write_text(config.read_text())
    monkeypatch.chdir(project)
    _assert_sync_stops_before_remote(
        cli_runner,
        ["--project-dir", str(project)],
        "--project-dir requires an explicit config",
    )


@pytest.mark.parametrize("env_var", ["CREWSTER_CONFIG", "HPC_CONFIG"])
def test_project_dir_with_env_config(cli_runner, temp_dir, monkeypatch, env_var):
    """An env-var config (including the legacy $HPC_CONFIG) counts as an
    explicit config for --project-dir"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.setenv(env_var, str(config))
    monkeypatch.chdir(project)
    result, call_args = _sync_rsync_args(
        cli_runner, ["sync", "--project-dir", str(project)]
    )
    assert result.exit_code == 0
    assert any(str(project.resolve()) in str(a) for a in call_args)


def test_config_expands_tilde(cli_runner, temp_dir, monkeypatch):
    """A literal tilde in --config (unexpanded by the shell) is expanded,
    matching the --project-dir behavior on the same command line"""
    _config, project = _project_dir_layout(temp_dir)
    monkeypatch.setenv("HOME", str(temp_dir))
    monkeypatch.chdir(project)
    result, call_args = _sync_rsync_args(
        cli_runner,
        ["sync", "--config", "~/configs/crewster.toml", "--project-dir", str(project)],
    )
    assert result.exit_code == 0
    assert any(str(project.resolve()) in str(a) for a in call_args)


def test_project_dir_unknown_user_tilde_errors(cli_runner, temp_dir, monkeypatch):
    """A tilde path naming an unknown user exits 1 cleanly instead of
    surfacing Path.expanduser's RuntimeError as a traceback"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.chdir(project)
    _assert_sync_stops_before_remote(
        cli_runner,
        [
            "--config",
            str(config),
            "--project-dir",
            "~no_such_user_crewster_test/proj",
        ],
        "Cannot expand user in --project-dir",
    )


def test_project_dir_expands_tilde(cli_runner, temp_dir, monkeypatch):
    """A literal tilde path (unexpanded by the shell) is expanded, mirroring
    pull_dir handling"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.setenv("HOME", str(temp_dir))
    monkeypatch.chdir(project)
    result, call_args = _sync_rsync_args(
        cli_runner, ["sync", "--config", str(config), "--project-dir", "~/project"]
    )
    assert result.exit_code == 0
    assert any(str(project.resolve()) in str(a) for a in call_args)


@pytest.fixture
def home(temp_dir, monkeypatch) -> Path:
    """An empty home directory, two levels below ``temp_dir``."""
    path = temp_dir.resolve() / "users" / "me"
    path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(path))
    return path


def _enter_project(monkeypatch, project: Path, pull_dir: str) -> None:
    """Make ``project`` the current directory, with a config file that sets
    ``sync.pull_dir``."""
    _write_config(project, f'[sync]\npull_dir = "{pull_dir}"\n')
    monkeypatch.chdir(project)


def _refused_root(root: Path, origin: str) -> str:
    return (
        f"Error: refusing to sync {root}: it is or contains your home directory. "
        f"It is the project root because {origin}."
    )


def _refused_pull_dir(pull_dir: Path) -> str:
    return (
        f"Error: refusing to pull into {pull_dir}: it is or contains your home "
        "directory. It is the pull destination because of sync.pull_dir."
    )


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]], ids=["apply", "dry-run"])
@pytest.mark.parametrize("direction", [[], ["--push"], ["--pull"]])
def test_sync_refuses_home_as_project_root(
    cli_runner, temp_dir, home, direction, dry_run
):
    config, _ = _project_dir_layout(temp_dir)
    _assert_sync_stops_before_remote(
        cli_runner,
        ["-c", str(config), "--project-dir", str(home), *direction, *dry_run],
        _refused_root(home, "of --project-dir"),
    )


def test_sync_refuses_relative_project_dir_at_home(
    cli_runner, temp_dir, home, monkeypatch
):
    config, _ = _project_dir_layout(temp_dir)
    monkeypatch.chdir(home)
    _assert_sync_stops_before_remote(
        cli_runner,
        ["--push", "-c", str(config), "--project-dir", "."],
        _refused_root(home, "of --project-dir"),
    )


def test_sync_refuses_ancestor_of_home(cli_runner, temp_dir, home):
    config, _ = _project_dir_layout(temp_dir)
    for ancestor in home.parents[:2]:
        _assert_sync_stops_before_remote(
            cli_runner,
            ["-c", str(config), "--project-dir", str(ancestor)],
            _refused_root(ancestor, "of --project-dir"),
        )


@pytest.mark.parametrize(
    "args", [["-c", "~/crewster.toml"], []], ids=["-c", "discovered"]
)
def test_sync_refuses_config_file_in_home(cli_runner, home, monkeypatch, args):
    _write_config(home)
    monkeypatch.chdir(home)
    _assert_sync_stops_before_remote(
        cli_runner, args, _refused_root(home, "it holds the config file")
    )


@pytest.mark.parametrize(
    "rename",
    [
        lambda path: path.parent / path.name.upper(),
        lambda path: Path("/System/Volumes/Data", *path.parts[1:]),
    ],
    ids=["letter-case", "macos-data-volume"],
)
def test_sync_refuses_home_under_name_resolve_keeps(cli_runner, temp_dir, home, rename):
    """``Path.resolve`` does not turn these names into the usual one, so only the
    directory's identity shows that it is, or contains, the home directory"""
    config, _ = _project_dir_layout(temp_dir)
    for directory in (home, home.parent):
        renamed = rename(directory)
        if not renamed.exists():
            pytest.skip("this file system has no such second name")
        assert renamed.resolve() != directory
        _assert_sync_stops_before_remote(
            cli_runner,
            ["-c", str(config), "--project-dir", str(renamed)],
            _refused_root(renamed, "of --project-dir"),
        )


def test_reaches_home_through_another_name_for_an_ancestor(temp_dir, home):
    alias = temp_dir / "alias"
    alias.symlink_to(home.parent)
    assert cli._reaches_home(alias)


def test_reaches_home_only_from_home_and_its_ancestors(temp_dir, home, monkeypatch):
    sibling = home.parent / "me2"
    below = home / "users"
    for directory in (sibling, below):
        directory.mkdir()
    # A file where a part of the home path would continue the search.
    (sibling / "users").write_text("")
    # rsync copies this as a link, without the files of the home directory.
    (sibling / home.name).symlink_to(home)
    for directory in (sibling, below, temp_dir / "missing"):
        assert not cli._reaches_home(directory)

    monkeypatch.setenv("HOME", "/")
    assert cli._reaches_home(Path("/"))
    assert not cli._reaches_home(home)


@pytest.mark.parametrize("args", [[], ["--pull"], ["--pull", "--dry-run"]])
def test_sync_refuses_home_as_pull_dir(cli_runner, temp_dir, home, monkeypatch, args):
    """A two-way sync does not push first"""
    project = temp_dir / "project"
    project.mkdir()
    _enter_project(monkeypatch, project, pull_dir="~")
    _assert_sync_stops_before_remote(cli_runner, args, _refused_pull_dir(home))


def test_sync_pull_dir_with_unknown_user_stops_before_push(
    cli_runner, temp_dir, monkeypatch
):
    _enter_project(monkeypatch, temp_dir, pull_dir="~no_such_user_crewster_test/x")
    _assert_sync_stops_before_remote(
        cli_runner, [], "Cannot expand user in sync.pull_dir"
    )


@pytest.mark.parametrize("pull_dir", ["~", "~no_such_user_crewster_test/x"])
def test_sync_push_ignores_pull_dir(cli_runner, temp_dir, home, monkeypatch, pull_dir):
    project = home / "project"
    project.mkdir()
    _enter_project(monkeypatch, project, pull_dir=pull_dir)
    result, call_args = _sync_rsync_args(cli_runner, ["sync", "--push"])
    assert result.exit_code == 0
    assert f"{project}/" in call_args


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]], ids=["apply", "dry-run"])
def test_sync_pull_from_home_root_into_new_pull_dir(
    cli_runner, temp_dir, home, monkeypatch, dry_run
):
    """Such a pull neither reads nor writes the project root, so it goes on; the
    destination does not exist yet"""
    pull_dir = temp_dir.resolve() / "results"
    _enter_project(monkeypatch, home, pull_dir=str(pull_dir))
    result, call_args = _sync_rsync_args(cli_runner, ["sync", "--pull", *dry_run])
    assert result.exit_code == 0
    assert call_args[-1] == f"{pull_dir}/"
    assert f"{home}/" not in call_args
    assert pull_dir.exists() == (not dry_run)


def test_sync_home_root_is_refused_with_separate_pull_dir(
    cli_runner, temp_dir, home, monkeypatch
):
    """The push of a two-way sync still reads the project root"""
    pull_dir = temp_dir / "results"
    _enter_project(monkeypatch, home, pull_dir=str(pull_dir))
    _assert_sync_stops_before_remote(
        cli_runner, [], _refused_root(home, "it holds the config file")
    )
    assert not pull_dir.exists()


def _submit_with_project_dir(cli_runner, config, project):
    """Invoke ``submit`` with --project-dir under a mocked JobManager.
    Returns (result, mocked JobManager instance)."""
    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.submit_run.return_value = "12345678"
        result = cli_runner.invoke(
            app,
            [
                "submit",
                "echo hi",
                "--config",
                str(config),
                "--project-dir",
                str(project),
            ],
        )
    return result, instance


def test_submit_run_metadata_under_project_dir(cli_runner, temp_dir, monkeypatch):
    """Run metadata (.crewster/runs) is created under the override, not next
    to the config file"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.chdir(project)
    result, _ = _submit_with_project_dir(cli_runner, config, project)
    assert result.exit_code == 0
    assert (project / ".crewster" / "runs").is_dir()
    assert not (config.parent / ".crewster").exists()


def test_submit_cwd_relative_inside_project_dir(cli_runner, temp_dir, monkeypatch):
    """With CWD inside a subdirectory of the override, the remote offset is
    that subdirectory (the positive cwd_relative path, not the fallback)"""
    config, project = _project_dir_layout(temp_dir)
    subdir = project / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    result, instance = _submit_with_project_dir(cli_runner, config, project)
    assert result.exit_code == 0
    assert instance.submit_run.call_args.kwargs["cwd_relative"] == Path("subdir")


def test_submit_cwd_relative_outside_project_dir_falls_back(
    cli_runner, temp_dir, monkeypatch
):
    """With CWD outside the overridden project root, the offset falls back to
    the root itself (existing ValueError fallback preserved)"""
    config, project = _project_dir_layout(temp_dir)
    monkeypatch.chdir(config.parent)
    result, instance = _submit_with_project_dir(cli_runner, config, project)
    assert result.exit_code == 0
    assert instance.submit_run.call_args.kwargs["cwd_relative"] == Path(".")


def test_init_does_not_walk_up(cli_runner, temp_dir, monkeypatch):
    """init creates crewster.toml in CWD, does not walk up"""
    _write_config(temp_dir)
    child = temp_dir / "subdir"
    child.mkdir()
    monkeypatch.chdir(child)
    result = cli_runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (child / "crewster.toml").exists()


def test_job_output_follow_in_help(cli_runner):
    result = cli_runner.invoke(app, ["job-output", "--help"])
    assert result.exit_code == 0
    assert "--follow" in result.stdout
    assert "-f" in result.stdout


def _setup_run_meta(temp_dir, run_id="r1", job_id: str | None = "12345678"):
    """Write crewster.toml + a fake run meta so a command can look up the run.

    ``job_id=None`` leaves the job ID out of the meta."""
    _write_config(temp_dir)
    runs_dir = temp_dir / ".crewster" / "runs" / run_id
    runs_dir.mkdir(parents=True)
    (runs_dir / "meta.toml").write_text(
        f'run_id = "{run_id}"\n'
        f'cmd = "echo hi"\n'
        f'status = "running"\n' + (f'job_id = "{job_id}"\n' if job_id else "")
    )


@pytest.mark.parametrize("command", ["status", "job-output", "wait"])
def test_run_without_job_id_errors(cli_runner, temp_dir, monkeypatch, command):
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir, job_id=None)
    result = cli_runner.invoke(app, [command, "r1"])
    assert_error(result, "Run r1 has no job ID")


def test_job_output_follow_passes_error_flag(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    with patch("crewster.cli.JobManager") as mock_job_cls:
        mock_job = MagicMock()
        mock_job.tail_job_output.return_value = 0
        mock_job_cls.return_value = mock_job

        result = cli_runner.invoke(app, ["job-output", "-f", "-e", "r1"])
        assert result.exit_code == 0
        mock_job.tail_job_output.assert_called_once_with("r1", "12345678", error=True)
        mock_job.get_job_output.assert_not_called()


def test_job_output_follow_propagates_exit_code(cli_runner, temp_dir, monkeypatch):
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    with patch("crewster.cli.JobManager") as mock_job_cls:
        mock_job = MagicMock()
        mock_job.tail_job_output.return_value = 130  # Ctrl-C
        mock_job_cls.return_value = mock_job

        result = cli_runner.invoke(app, ["job-output", "-f", "r1"])
        assert result.exit_code == 130


def test_job_output_without_follow_uses_get_job_output(
    cli_runner, temp_dir, monkeypatch
):
    """Regression guard: --follow=False must still use the cat-based path."""
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    with patch("crewster.cli.JobManager") as mock_job_cls:
        mock_job = MagicMock()
        mock_job.get_job_output.return_value = "static output\n"
        mock_job_cls.return_value = mock_job

        result = cli_runner.invoke(app, ["job-output", "r1"])
        assert result.exit_code == 0
        mock_job.get_job_output.assert_called_once_with("r1", "12345678", error=False)
        mock_job.tail_job_output.assert_not_called()
        assert "static output" in result.stdout


@pytest.mark.parametrize("command", ["job-output", "wait"])
def test_unknown_id_does_not_create_runs_dir(
    cli_runner, temp_dir, monkeypatch, command
):
    """A failed lookup must not leave an empty .crewster tree behind:
    lookup commands only read run metadata and create nothing
    (https://github.com/ultimatile/crewster/issues/44)."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    result = cli_runner.invoke(app, [command, "nonexistent"])

    assert_error(result, "Run not found: nonexistent")
    # With no runs recorded, the project-root hint fires.
    assert "no runs recorded" in result.stderr
    assert not (temp_dir / ".crewster").exists()


def test_wait_unknown_id_with_stray_entries_still_hints(
    cli_runner, temp_dir, monkeypatch
):
    """Entries that are not recorded runs — a stray file, or a metadata-less
    dir left by an aborted submit — must not suppress the project-root hint:
    emptiness is defined by list_runs, not by raw directory contents."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])
    runs_dir = temp_dir / ".crewster" / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / ".DS_Store").write_text("")
    (runs_dir / "aborted_run").mkdir()

    result = cli_runner.invoke(app, ["wait", "nonexistent"])

    assert_error(result, "Run not found: nonexistent")
    assert "no runs recorded" in result.stderr


def test_wait_unknown_id_with_existing_runs_omits_root_hint(
    cli_runner, temp_dir, monkeypatch
):
    """With run metadata present, a lookup miss points at the id itself,
    not a project-root mismatch, so the hint is suppressed."""
    monkeypatch.chdir(temp_dir)
    _setup_run_meta(temp_dir)

    result = cli_runner.invoke(app, ["wait", "unknown-id"])

    assert_error(result, "Run not found: unknown-id")
    assert "no runs recorded" not in result.stderr


def test_list_without_runs_dir_prints_no_runs(cli_runner, temp_dir, monkeypatch):
    """`list` in a fresh project reports no runs without creating .crewster
    (https://github.com/ultimatile/crewster/issues/44)."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    result = cli_runner.invoke(app, ["list"])

    assert result.exit_code == 0
    assert "No runs found." in result.stdout
    assert not (temp_dir / ".crewster").exists()


def test_status_unknown_id_does_not_create_runs_dir(cli_runner, temp_dir, monkeypatch):
    """An unknown id falls back to scheduler lookup (mocked here), and the
    metadata miss must not create .crewster
    (https://github.com/ultimatile/crewster/issues/44)."""
    monkeypatch.chdir(temp_dir)
    cli_runner.invoke(app, ["init"])

    with patch("crewster.cli.JobManager") as MockJobManager:
        instance = MockJobManager.return_value
        instance.get_job_detail.return_value = []
        instance.get_job_status.return_value = JobStatus.PENDING
        result = cli_runner.invoke(app, ["status", "12345678"])

    assert result.exit_code == 0
    assert not (temp_dir / ".crewster").exists()


# Workdirs that cannot be resolved, each with the outcome of its remote lookup
# and the reason the error gives.
_UNRESOLVABLE_WORKDIRS = [
    pytest.param(
        "/scratch/${WORK}/proj",
        make_ssh_failure("", cmd="printenv WORK"),
        "WORK is not set",
        id="unset",
    ),
    pytest.param(
        "/scratch/$(id)/proj",
        AssertionError("SSH must not be used for a rejected workdir"),
        "unsupported characters '$'",
        id="rejected",
    ),
    pytest.param(
        "/scratch/${WORK}/proj",
        SSHError("SSH command failed (exit 255): printenv WORK", returncode=255),
        "SSH command failed (exit 255)",
        id="ssh-failed",
    ),
    pytest.param(
        "/scratch/${WORK}/proj",
        FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), "ssh"),
        "No such file or directory: 'ssh'",
        id="ssh-missing",
    ),
]


@pytest.mark.parametrize(
    "argv",
    [
        ["sync"],
        ["sync", "--pull"],
        ["sync", "--dry-run"],
        ["exec", "hostname"],
        ["submit", "hostname"],
        ["job-output", "r1"],
        ["job-output", "-f", "r1"],
    ],
    ids=" ".join,
)
@pytest.mark.parametrize(("workdir", "lookup_error", "reason"), _UNRESOLVABLE_WORKDIRS)
def test_unresolvable_workdir_stops_the_command(
    cli_runner: CliRunner,
    temp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    workdir: str,
    lookup_error: Exception,
    reason: str,
) -> None:
    """The command prints an error and exits 1 before it does anything else, on
    the remote host or in the local run directory."""
    monkeypatch.chdir(temp_dir)
    if argv[0] == "job-output":
        _setup_run_meta(temp_dir)
    _write_config(temp_dir, workdir=workdir)
    before = sorted(temp_dir.rglob("*"))

    with (
        patch("crewster.ssh.SSHManager.run_command", side_effect=lookup_error) as run,
        patch("crewster.ssh.SSHManager.run_script") as run_script,
        patch("crewster.sync.subprocess.run") as rsync,
    ):
        result = cli_runner.invoke(app, argv)

    assert_error(result, f"Error: cannot resolve workdir {workdir!r}: ")
    assert reason in result.stderr
    assert result.stdout == ""
    assert run.call_count <= 1
    run_script.assert_not_called()
    rsync.assert_not_called()
    assert sorted(temp_dir.rglob("*")) == before


@pytest.mark.parametrize(
    "argv", [["sync"], ["exec", "hostname"], ["submit", "hostname"]], ids=" ".join
)
def test_workdir_option_is_resolved_like_the_config_value(
    cli_runner: CliRunner,
    temp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    with patch(
        "crewster.ssh.SSHManager.run_command",
        side_effect=make_ssh_failure("", cmd="printenv WORK"),
    ) as run:
        result = cli_runner.invoke(app, [*argv, "--workdir", "${WORK}/proj"])
    assert_error(result, "Error: cannot resolve workdir '${WORK}/proj': WORK is not")
    run.assert_called_once_with("printenv", ["WORK"])


@pytest.mark.parametrize(
    "argv", [["sync"], ["exec", "hostname"], ["submit", "hostname"]], ids=" ".join
)
def test_empty_workdir_option_does_not_fall_back_to_the_config(
    cli_runner: CliRunner,
    temp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    """As from ``--workdir "$DEST"`` with ``DEST`` unset."""
    monkeypatch.chdir(temp_dir)
    _write_config(temp_dir)
    with patch("crewster.ssh.subprocess.run") as run:
        result = cli_runner.invoke(app, [*argv, "--workdir", ""])
    assert_error(result, "Error: cannot resolve workdir '': it is empty")
    run.assert_not_called()


def test_variable_in_workdir_names_one_directory(temp_dir: Path) -> None:
    """``sync``, ``exec``, ``submit`` and ``job-output`` agree on the directory
    that a ``workdir`` with a variable names
    (https://github.com/ultimatile/crewster/issues/75). The scripts in
    ``fake_cluster`` run the remote side here, with ``USER=alice``."""
    root = temp_dir.resolve()
    scratch = root / "scratch"
    project = root / "proj"
    (project / "sub").mkdir(parents=True)
    (project / "sub" / "data.txt").touch()
    _write_config(project, workdir=f"{scratch}/${{USER}}/myproj")
    job_dir = str(scratch / "alice" / "myproj" / "sub")

    def crewster(*args: str) -> str:
        proc = _run_process(
            project / "sub", *args, path=str(FAKE_CLUSTER), capture_output=True
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout

    crewster("sync", "--push")
    command = "pwd; ls"
    assert crewster("exec", command).splitlines() == [job_dir, "data.txt"]
    assert "Job ID: 77" in crewster("submit", command)
    assert crewster("job-output", "77").splitlines() == [job_dir, "data.txt"]
    # In particular, no directory is literally named ${USER}.
    assert [p.name for p in scratch.iterdir()] == ["alice"]


@pytest.mark.parametrize("exit_code", [0, 3])
def test_control_directory_is_gone_after_the_command(
    temp_dir: Path, exit_code: int
) -> None:
    """The directory of the ssh control socket exists while ``ssh`` runs, and
    not after ``crewster`` has exited."""
    _write_config(temp_dir)
    bin_dir = temp_dir / "bin"
    bin_dir.mkdir()
    seen = temp_dir / "seen"
    ssh = bin_dir / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        'for arg; do case "$arg" in ControlPath=*)\n'
        f'    ls -d "$(dirname "${{arg#ControlPath=}}")" >> "{seen}"\n'
        "esac; done\n"
        f"exit {exit_code}\n"
    )
    ssh.chmod(0o755)
    proc = _run_process(
        temp_dir, "exec", "true", path=str(bin_dir), capture_output=True
    )
    assert proc.returncode == exit_code, proc.stderr
    [directory] = seen.read_text().splitlines()
    assert not Path(directory).exists()
