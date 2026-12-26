"""Resolution of the remote working directory"""

from functools import cache, partial

from .config import _SAFE_VAR_REF, SHELL_SPECIAL, _dq_forbidden_chars
from .ssh import SSHError, SSHManager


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
    value = result.stdout.removesuffix("\n")
    if not value:
        raise ValueError(f"{name} is empty in the environment of commands run over SSH")
    if bad := SHELL_SPECIAL & set(value):
        raise ValueError(
            f"the remote value of {name} contains unsupported characters: "
            f"{''.join(sorted(bad))!r}"
        )
    return value


def resolve_workdir(ssh_manager: SSHManager, workdir: str) -> str:
    """Return the remote directory that ``workdir`` names, as a literal path.

    A leading ``~`` (alone or before ``/``) and ``$NAME`` / ``${NAME}``
    references are replaced with their values on the remote host.

    Raises ``ValueError`` when ``workdir`` contains any other ``$`` form or a
    character that ``_dq_forbidden_chars`` reports, when a value is unset, empty
    or contains a ``SHELL_SPECIAL`` character, or when the resulting path starts with
    ``~``, as for ``~user``. An unset or empty value would otherwise name a
    different directory. A lookup that exits 1 counts as unset. Any other error
    of ``SSHManager.run_command``, such as a failed connection, propagates.
    """
    if bad := _dq_forbidden_chars(workdir):
        raise ValueError(
            f"unsupported characters {''.join(sorted(bad))!r}; "
            "only $NAME and ${NAME} references are expanded"
        )
    lookup = cache(partial(_remote_variable, ssh_manager))
    prefix, rest = "", workdir
    if workdir == "~" or workdir.startswith("~/"):
        prefix, rest = lookup("HOME"), workdir[1:]
    path = prefix + _SAFE_VAR_REF.sub(lambda m: lookup(m["braced"] or m["bare"]), rest)
    # rsync leaves a leading ~ for the remote shell to expand, and every other
    # command takes it literally.
    if path.startswith("~"):
        raise ValueError(
            f"unsupported path {path!r}; "
            "only a ~ or ~/ at the start of workdir itself is expanded"
        )
    return path
