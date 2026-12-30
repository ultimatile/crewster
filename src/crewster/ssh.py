"""SSH connection management"""

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import weakref
from dataclasses import dataclass
from functools import cached_property

# What running a local command raises when it cannot return a result: OSError
# when the command cannot be started or ``SSHManager`` cannot use its control
# directory, ValueError when an argument holds a NUL byte or the captured output
# cannot be decoded (UnicodeDecodeError is a ValueError).
COMMAND_ERRORS = (OSError, ValueError)


class SSHError(Exception):
    """SSH operation error.

    ``stderr`` carries the remote command's captured stderr separately from
    the human-readable message so callers can classify the failure (e.g. a
    scheduler's job-id rejection signature) without parsing the message
    string, whose format is a display concern. ``None`` when the failure
    had no captured stderr (or the raise site predates capture).

    ``returncode`` is the exit code of the ``ssh`` process as ``subprocess``
    reports it: the remote command's own, 255 when ssh itself failed, or a
    negative number when a signal ended ssh. ``None`` when the error does not
    come from a command's exit code.
    """

    def __init__(
        self,
        message: str,
        *,
        stderr: str | None = None,
        returncode: int | None = None,
    ):
        super().__init__(message)
        self.stderr = stderr
        self.returncode = returncode


@dataclass
class CommandResult:
    """Result of SSH command execution"""

    returncode: int
    stdout: str
    stderr: str


class SSHManager:
    """SSH connection and command execution manager"""

    def __init__(
        self,
        host: str,
        user: str | None = None,
        use_control_master: bool = True,
    ):
        self._validate_target_component("host", host)
        if user is not None:
            self._validate_target_component("user", user)
        self.host = host
        self.user = user
        self.use_control_master = use_control_master

    @cached_property
    def _control_dir(self) -> str:
        """Directory for this manager's control socket, open only to the user.

        It is created on first use, and removed when the manager is discarded
        or the interpreter exits. A signal that kills the process leaves it
        behind.
        """
        # Not the default temporary directory: its path can be long, and the
        # path of a Unix socket is limited to about 100 bytes.
        directory = tempfile.mkdtemp(prefix="crewster_", dir="/tmp")
        weakref.finalize(self, shutil.rmtree, directory, ignore_errors=True)
        return directory

    @property
    def _control_path(self) -> str:
        """Path of the control socket. Read it anew for each command.

        A directory that is gone is replaced by one with a new name. Raises
        OSError when the directory cannot be created or belongs to another
        user. Root may use any user's directory.
        """
        # Temporary-file cleaners delete empty directories that have not changed
        # for days, which can happen while ``wait`` cannot reach the host. The
        # explicit times matter: only the owner and root may set them, while
        # anyone with write access may set the current time.
        now = time.time()
        directory = self._control_dir
        try:
            os.utime(directory, (now, now), follow_symlinks=False)
        except FileNotFoundError:
            del self._control_dir  # the next read creates a new one
        return f"{self._control_dir}/ssh"

    def _validate_target_component(self, label: str, value: str) -> None:
        """Reject values that could be treated as ssh options"""
        if not value:
            raise ValueError(f"{label} must not be empty")
        if value.startswith("-"):
            raise ValueError(f"{label} must not start with '-'")
        if re.search(r"\s", value):
            raise ValueError(f"{label} must not contain whitespace")

    def _build_ssh_command(self, cmd: str, has_input: bool = False) -> list[str]:
        """Build SSH command with options"""
        ssh_cmd = ["ssh", "-q"]

        if has_input:
            # With ``RequestTTY force`` in the user's ssh config, the remote
            # terminal would echo the input into the output, and the command
            # would never see the end of its input.
            ssh_cmd.append("-T")

        if self.use_control_master:
            ssh_cmd.extend(
                [
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    f"ControlPath={self._control_path}",
                    "-o",
                    "ControlPersist=10m",
                ]
            )

        target = f"{self.user}@{self.host}" if self.user else self.host
        ssh_cmd.append(target)
        ssh_cmd.append(cmd)

        return ssh_cmd

    def _validate_command_name(self, cmd: str) -> None:
        """Validate command name for safe execution"""
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", cmd):
            raise ValueError(f"Invalid command name: {cmd!r}")

    def test_connection(self) -> bool:
        """Test SSH connection"""
        try:
            result = subprocess.run(
                self._build_ssh_command("exit 0"),
                capture_output=True,
                text=True,
                check=False,
            )
            return result.returncode == 0
        except COMMAND_ERRORS:
            return False

    def run_script(self, script: str) -> int:
        """Execute a shell script on remote host, streaming output to terminal.

        Pipes script to 'bash -s' via SSH. Returns the process exit code.
        """
        result = subprocess.run(
            self._build_ssh_command("bash -s", has_input=True),
            input=script,
            text=True,
            check=False,
        )
        return result.returncode

    def run_command(
        self,
        cmd: str,
        args: list[str] | None = None,
        input_text: str | None = None,
    ) -> CommandResult:
        """Execute command on remote host"""
        if args is None:
            args = []
        self._validate_command_name(cmd)
        quoted_parts = [shlex.quote(cmd), *[shlex.quote(arg) for arg in args]]
        command = " ".join(quoted_parts)

        result = subprocess.run(
            self._build_ssh_command(command, has_input=input_text is not None),
            capture_output=True,
            text=True,
            check=False,
            input=input_text,
        )

        if result.returncode != 0:
            # Include exit code, the executed remote command, and both
            # streams so tools that emit diagnostics on stdout (e.g. pjsub
            # rejections, anything printing `[ERR.] ...` on stdout) are
            # not silently swallowed. Empty sections are omitted to keep
            # the common stderr-only case readable.
            parts = [f"SSH command failed (exit {result.returncode}): {command}"]
            if result.stdout:
                parts.append(f"stdout:\n{result.stdout.rstrip()}")
            if result.stderr:
                parts.append(f"stderr:\n{result.stderr.rstrip()}")
            # Empty stderr is normalized to None so the field stays a
            # reliable "no captured stderr" sentinel per the class docstring.
            raise SSHError(
                "\n".join(parts),
                stderr=result.stderr or None,
                returncode=result.returncode,
            )

        return CommandResult(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def run_streaming(
        self,
        cmd: str,
        args: list[str] | None = None,
    ) -> int:
        """Execute command on remote host, streaming stdout/stderr to terminal.

        Mirrors run_command's argument shape and shell-injection defenses, but
        does not capture output — the remote process writes directly to the
        local terminal. Use for long-running, output-producing commands such
        as `tail -F`. Returns the SSH process exit code; does not raise on
        non-zero exit.

        On Ctrl-C, both Python and the SSH client receive SIGINT (foreground
        process group). subprocess.run kills + reaps the child and re-raises
        KeyboardInterrupt; we convert that to the conventional shell exit
        code 130 so callers can propagate cleanly without aborting.
        """
        if args is None:
            args = []
        self._validate_command_name(cmd)
        quoted_parts = [shlex.quote(cmd), *[shlex.quote(arg) for arg in args]]
        command = " ".join(quoted_parts)

        try:
            result = subprocess.run(self._build_ssh_command(command), check=False)
        except KeyboardInterrupt:
            return 130
        return result.returncode
