"""SSH manager tests"""

import gc
import os
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, _Call, patch

import pytest
from command_error_fixtures import COMMAND_ERROR_CASES
from rejection_fixtures import SACCT_ID_REJECTION_STDERR

from crewster.ssh import SSHError, SSHManager


def _recorded_run(
    call: Callable[[SSHManager], object], *, use_control_master: bool = True
) -> _Call:
    """Return the ``subprocess.run`` call that ``call`` makes. The patched
    ``subprocess.run`` reports success with empty output."""
    manager = SSHManager(host="myhpc", use_control_master=use_control_master)
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        call(manager)
    return mock_run.call_args


class TestSSHManagerInit:
    def test_init_with_host(self):
        manager = SSHManager(host="myhpc")
        assert manager.host == "myhpc"

    def test_init_with_user(self):
        manager = SSHManager(host="myhpc", user="testuser")
        assert manager.user == "testuser"

    def test_init_rejects_empty_host(self):
        with pytest.raises(ValueError):
            SSHManager(host="")

    def test_init_rejects_host_starting_with_dash(self):
        with pytest.raises(ValueError):
            SSHManager(host="-oProxyCommand=bad")

    def test_init_rejects_host_with_whitespace(self):
        with pytest.raises(ValueError):
            SSHManager(host="bad host")

    def test_init_rejects_user_starting_with_dash(self):
        with pytest.raises(ValueError):
            SSHManager(host="myhpc", user="-oProxyCommand=bad")

    def test_init_rejects_user_with_whitespace(self):
        with pytest.raises(ValueError):
            SSHManager(host="myhpc", user="bad user")


class TestSSHManagerConnection:
    def test_test_connection_success(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            assert manager.test_connection() is True

    def test_test_connection_failure(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1)
            assert manager.test_connection() is False

    @pytest.mark.parametrize("error", COMMAND_ERROR_CASES)
    def test_test_connection_false_on_command_error(self, error):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run", side_effect=error):
            assert manager.test_connection() is False


class TestSSHManagerRunCommand:
    def test_run_command_success(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="output",
                stderr="",
            )
            result = manager.run_command("echo", ["hello"])
            assert result.returncode == 0
            assert result.stdout == "output"

    def test_run_command_with_quiet_option(self):
        recorded = _recorded_run(lambda m: m.run_command("echo", ["hello"]))
        assert "-q" in recorded.args[0]

    def test_run_command_failure_raises(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="Connection refused",
            )
            with pytest.raises(SSHError):
                manager.run_command("echo", ["hello"])

    def test_run_command_failure_includes_exit_code_and_command(self):
        # The message always contains the exit code and the executed
        # remote command so callers can locate which invocation failed
        # without re-running with extra logging.
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=42, stdout="", stderr="boom")
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("echo", ["hello"])
            msg = str(exc_info.value)
            assert msg.startswith("SSH command failed (exit 42):")
            assert "echo hello" in msg

    def test_run_command_failure_with_only_stderr_omits_stdout_section(self):
        # Typical SSH-transport / cat-missing-file failure: only stderr
        # carries the diagnostic. The empty stdout section must be
        # omitted so the message stays readable.
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="cat: /missing: No such file or directory\n",
            )
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("cat", ["/missing"])
            msg = str(exc_info.value)
            assert "stderr:\ncat: /missing: No such file or directory" in msg
            assert "stdout:" not in msg

    def test_run_command_failure_with_only_stdout_surfaces_it(self):
        # pjsub rejections and other tools that emit error text on stdout
        # used to vanish behind an empty trailing colon. The enriched
        # message must include the stdout section so the diagnostic is
        # visible to the caller.
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="[ERR.] PJM 0000 pjsub Invalid option specified\n",
                stderr="",
            )
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("pjsub", ["bad.sh"])
            msg = str(exc_info.value)
            assert "stdout:\n[ERR.] PJM 0000 pjsub Invalid option specified" in msg
            assert "stderr:" not in msg

    def test_run_command_failure_with_both_streams_includes_both(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=2, stdout="partial output\n", stderr="warning then error\n"
            )
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("some_cmd")
            msg = str(exc_info.value)
            assert "stdout:\npartial output" in msg
            assert "stderr:\nwarning then error" in msg

    def test_run_command_failure_carries_structured_fields(self):
        # The raised SSHError exposes the remote stderr and the exit code
        # as fields so callers (JobManager's id-rejection classification,
        # resolve_workdir's unset-variable check) can classify the failure
        # without parsing the display message.
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr=SACCT_ID_REJECTION_STDERR,
            )
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("sacct", ["-j", "r1"])
            assert exc_info.value.stderr == SACCT_ID_REJECTION_STDERR
            assert exc_info.value.returncode == 1

    def test_ssherror_fields_default_to_none(self):
        # Raise sites without a captured stderr or an exit code must
        # still construct with the message alone.
        error = SSHError("boom")
        assert error.stderr is None
        assert error.returncode is None

    def test_run_command_failure_with_empty_streams_keeps_command_and_code(self):
        # Boundary case: command failed but produced no output. The
        # message must still be informative — exit code and command name
        # remain — even though there is nothing else to surface.
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=255, stdout="", stderr="")
            with pytest.raises(SSHError) as exc_info:
                manager.run_command("hostname")
            msg = str(exc_info.value)
            assert msg == "SSH command failed (exit 255): hostname"
            # Empty stderr normalizes to None so the field stays a reliable
            # "no captured stderr" sentinel.
            assert exc_info.value.stderr is None

    def test_run_command_captures_stderr(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="output",
                stderr="warning message",
            )
            result = manager.run_command("some_cmd")
            assert result.stderr == "warning message"


class TestSSHManagerRunScript:
    def test_run_script_uses_bash_stdin(self):
        recorded = _recorded_run(lambda m: m.run_script("echo hello"))
        assert recorded.args[0][-1] == "bash -s"
        assert recorded.kwargs["input"] == "echo hello"
        assert recorded.kwargs["text"] is True

    def test_run_script_does_not_capture_output(self):
        recorded = _recorded_run(lambda m: m.run_script("echo hello"))
        assert "capture_output" not in recorded.kwargs

    def test_run_script_returns_exit_code(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=42)
            assert manager.run_script("exit 42") == 42


class TestSSHManagerTerminal:
    @pytest.mark.parametrize(
        ("call", "disabled"),
        [
            pytest.param(
                lambda m: m.run_command("cat", input_text="x"), True, id="input"
            ),
            pytest.param(
                lambda m: m.run_command("cat", input_text=""), True, id="empty-input"
            ),
            pytest.param(lambda m: m.run_script("x"), True, id="script"),
            pytest.param(lambda m: m.run_command("cat"), False, id="no-input"),
            pytest.param(lambda m: m.run_streaming("cat"), False, id="streaming"),
        ],
    )
    def test_terminal_is_disabled_only_for_commands_with_input(
        self, call: Callable[[SSHManager], object], disabled: bool
    ) -> None:
        *options, _host, _command = _recorded_run(call).args[0]
        assert ("-T" in options) is disabled


class TestSSHManagerControlMaster:
    def test_control_master_options_included(self):
        recorded = _recorded_run(
            lambda m: m.run_command("echo", ["hello"]), use_control_master=True
        )
        args_str = " ".join(recorded.args[0])
        assert "ControlMaster" in args_str
        assert "ControlPath" in args_str


def _control_path(manager: SSHManager) -> Path:
    """Return the ControlPath of the next ssh command of ``manager``. The
    directory it lies in lives only as long as ``manager``."""
    prefix = "ControlPath="
    [option] = [
        arg for arg in manager._build_ssh_command("true") if arg.startswith(prefix)
    ]
    return Path(option.removeprefix(prefix))


class TestSSHManagerControlDirectory:
    def test_directory_is_open_only_to_the_user(self) -> None:
        manager = SSHManager(host="myhpc")
        info = _control_path(manager).parent.lstat()
        assert stat.S_ISDIR(info.st_mode)
        assert stat.S_IMODE(info.st_mode) == 0o700
        assert info.st_uid == os.geteuid()

    def test_path_is_kept_within_a_manager_only(self) -> None:
        manager, other = SSHManager(host="myhpc"), SSHManager(host="myhpc")
        assert _control_path(manager) == _control_path(manager)
        assert _control_path(manager) != _control_path(other)

    def test_path_length_does_not_depend_on_the_host(self) -> None:
        short, long = SSHManager(host="h"), SSHManager(host="h" * 200)
        assert len(str(_control_path(short))) == len(str(_control_path(long)))

    def test_path_does_not_depend_on_the_default_temporary_directory(
        self, monkeypatch: pytest.MonkeyPatch, temp_dir: Path
    ) -> None:
        monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
        manager = SSHManager(host="myhpc")
        assert not _control_path(manager).is_relative_to(temp_dir)

    def test_directory_is_removed_with_the_manager(self) -> None:
        manager = SSHManager(host="myhpc")
        path = _control_path(manager)
        path.touch()  # stands in for the socket of a connection still open
        del manager
        gc.collect()
        assert not path.parent.exists()

    @pytest.mark.parametrize("exit_code", [0, 3])
    def test_directory_is_removed_when_the_process_exits(self, exit_code: int) -> None:
        # Reading ``_control_path`` creates the directory.
        script = (
            "import sys; from crewster.ssh import SSHManager; "
            "manager = SSHManager('myhpc'); print(manager._control_path); "
            f"sys.exit({exit_code})"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        assert proc.returncode == exit_code, proc.stderr
        assert not Path(proc.stdout.strip()).parent.exists()

    @pytest.mark.parametrize("enabled", [True, False])
    def test_directory_is_created_only_for_connection_sharing(
        self, enabled: bool
    ) -> None:
        manager = SSHManager(host="myhpc", use_control_master=enabled)
        with patch("tempfile.mkdtemp", wraps=tempfile.mkdtemp) as mkdtemp:
            manager._build_ssh_command("true")
        assert mkdtemp.called is enabled

    def test_each_command_refreshes_the_directory(self) -> None:
        manager = SSHManager(host="myhpc")
        directory = _control_path(manager).parent
        os.utime(directory, (0, 0))
        before = time.time()
        _control_path(manager)
        assert directory.stat().st_mtime >= before - 1

    def test_refresh_does_not_follow_a_symlink(self, temp_dir: Path) -> None:
        manager = SSHManager(host="myhpc")
        manager._control_dir = str(temp_dir / "link")
        target = temp_dir / "target"
        target.mkdir()
        os.utime(target, (0, 0))
        Path(manager._control_dir).symlink_to(target)
        _control_path(manager)
        assert target.stat().st_mtime == 0

    def test_missing_directory_is_replaced_under_a_new_name(self) -> None:
        manager = SSHManager(host="myhpc")
        missing = _control_path(manager).parent
        missing.rmdir()
        replacement = _control_path(manager).parent
        assert replacement != missing
        assert replacement.is_dir()
        assert _control_path(manager).parent == replacement

    @pytest.mark.skipif(os.geteuid() == 0, reason="root may use any directory")
    def test_directory_of_another_user_is_an_error(self) -> None:
        manager = SSHManager(host="myhpc")
        # Set directly, not through ``mkdtemp``: the manager removes what
        # ``mkdtemp`` returns.
        manager._control_dir = os.path.realpath("/tmp")
        with pytest.raises(PermissionError):
            _control_path(manager)

    @pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
    def test_failed_creation_is_reported_like_a_failed_start(
        self, error: type[OSError]
    ) -> None:
        manager = SSHManager(host="myhpc")
        with (
            patch("tempfile.mkdtemp", side_effect=error("/tmp")),
            patch("subprocess.run") as mock_run,
        ):
            assert manager.test_connection() is False
            with pytest.raises(error):
                manager.run_command("true")
        mock_run.assert_not_called()


class TestSSHManagerRunStreaming:
    def test_run_streaming_does_not_capture_output(self):
        recorded = _recorded_run(
            lambda m: m.run_streaming("tail", ["-F", "/some/file"])
        )
        assert "capture_output" not in recorded.kwargs

    def test_run_streaming_returns_exit_code(self):
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=130)
            assert manager.run_streaming("tail", ["-F", "/path"]) == 130

    def test_run_streaming_validates_command(self):
        manager = SSHManager(host="myhpc")
        with pytest.raises(ValueError):
            manager.run_streaming("tail; rm -rf /", ["-F", "/path"])

    def test_run_streaming_quotes_args(self):
        recorded = _recorded_run(
            lambda m: m.run_streaming("tail", ["-F", "/path with space/file"])
        )
        assert "'/path with space/file'" in recorded.args[0][-1]

    def test_run_streaming_includes_control_master(self):
        recorded = _recorded_run(
            lambda m: m.run_streaming("tail", ["-F", "/path"]), use_control_master=True
        )
        args_str = " ".join(recorded.args[0])
        assert "ControlMaster" in args_str
        assert "ControlPath" in args_str

    def test_run_streaming_builds_tail_command(self):
        recorded = _recorded_run(
            lambda m: m.run_streaming("tail", ["-F", "/path/file"])
        )
        assert recorded.args[0][-1] == "tail -F /path/file"

    def test_run_streaming_no_args(self):
        recorded = _recorded_run(lambda m: m.run_streaming("hostname"))
        assert recorded.args[0][-1] == "hostname"

    def test_run_streaming_returns_130_on_keyboard_interrupt(self):
        """Ctrl-C during streaming: subprocess.run re-raises KeyboardInterrupt;
        we convert to the conventional SIGINT exit code so Typer does not abort.
        """
        manager = SSHManager(host="myhpc")
        with patch("subprocess.run", side_effect=KeyboardInterrupt):
            assert manager.run_streaming("tail", ["-F", "/path"]) == 130
