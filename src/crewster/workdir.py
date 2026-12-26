"""Resolution of the remote working directory"""

import re
import shlex
from functools import cache, partial

from .config import _SAFE_VAR_REF, _dq_forbidden_chars
from .ssh import SSHError, SSHManager

# The characters that a variable's value can hold. Nothing that receives the path
# interprets them after its first character. Besides what a shell interprets, they
# leave out wildcards and ~, which rsync leaves for the remote shell to expand, and
# %, which Slurm expands in output paths.
_LITERAL_CHARS = re.compile(r"[\w@+=:,./-]", re.ASCII)


def _remote_variable(ssh_manager: SSHManager, name: str) -> str:
    """Return the value of ``name`` in the environment of a command run over SSH."""
    try:
        result = ssh_manager.run_command("printenv", [name])
    except SSHError as e:
        # Exit code 1 is how printenv reports an unset variable. Whatever else
        # on the remote host exits 1 before printenv runs looks the same.
        if e.returncode != 1:
            raise
        raise ValueError(
            f"{name} is not set in the environment of commands run over SSH"
        ) from e
    # run_command reads its output as text, which also drops a carriage return at
    # the end of the value. Every command then uses the same path without it.
    value = result.stdout.removesuffix("\n")
    if not value:
        raise ValueError(f"{name} is empty in the environment of commands run over SSH")
    if bad := set(_LITERAL_CHARS.sub("", value)):
        raise ValueError(
            f"the remote value of {name} contains unsupported characters: "
            f"{''.join(sorted(bad))!r}"
        )
    return value


def resolve_workdir(ssh_manager: SSHManager, workdir: str) -> str:
    """Return the path of the remote directory that ``workdir`` names.

    A leading ``~`` (alone or before ``/``) and ``$NAME`` / ``${NAME}``
    references are replaced with their values on the remote host.

    Raises ``ValueError`` when ``workdir`` is empty, contains any other ``$`` form
    or a character that ``_dq_forbidden_chars`` reports, or starts with another
    ``~`` form, such as ``~user``; when a value is unset, empty or contains a
    character outside ``_LITERAL_CHARS``, other than a carriage return at its end,
    which is dropped; and when the resulting path starts with ``-`` or ``:``. An unset or empty value would otherwise name a different
    directory. A lookup that exits 1 counts as unset. Any other error of
    ``SSHManager.run_command``, such as a failed connection, propagates.

    Other characters in the text of ``workdir`` itself are accepted, although a
    shell, rsync or the scheduler can interpret some of them.
    """
    if not workdir:
        raise ValueError("it is empty")
    if bad := _dq_forbidden_chars(workdir):
        raise ValueError(
            f"unsupported characters {''.join(sorted(bad))!r}; "
            "only $NAME and ${NAME} references are expanded"
        )
    in_home = workdir == "~" or workdir.startswith("~/")
    if workdir.startswith("~") and not in_home:
        # rsync would let the remote shell expand it, unlike every other command.
        raise ValueError("a leading ~ is expanded only alone or before /")
    lookup = cache(partial(_remote_variable, ssh_manager))
    prefix, rest = (lookup("HOME"), workdir[1:]) if in_home else ("", workdir)
    path = prefix + _SAFE_VAR_REF.sub(lambda m: lookup(m["braced"] or m["bare"]), rest)
    # mkdir reads the first as options, and rsync the second as a daemon address.
    if path.startswith(("-", ":")):
        raise ValueError(f"the path must not start with {path[0]!r}")
    return path


def cd_command(directory: str) -> str:
    """Return the shell command that enters ``directory``, taken literally.

    A relative path gets a leading ``./``. Without it, ``cd`` searches CDPATH and
    reads ``-`` or a name such as ``-P`` as something other than a directory.
    ``..`` after a symbolic link still leads to the parent of the link, not of its
    target.
    """
    path = directory if directory.startswith("/") else f"./{directory}"
    return f"cd {shlex.quote(path)}"
