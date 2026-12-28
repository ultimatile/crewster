"""Configuration management"""

import errno
import os
import re
import shlex
import tomllib
from pathlib import Path
from typing import Any, Literal, get_args

import tomli_w
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

# A setup item is a table with one command key ``{command: args}`` plus an
# optional ``on`` key naming where the item runs (see ``_SETUP_SCOPES``).
# ``args`` is a string or list of arguments, except for ``export`` whose args is
# a ``{KEY: value}`` table. Bare strings are intentionally excluded: a raw,
# unvalidated command is arbitrary code execution, so arbitrary shell logic must
# go through a remote script invoked via ``{source = ["script.sh"]}`` instead.
SetupArgs = str | list[str] | dict[str, str]
SetupItem = dict[str, SetupArgs]

# Where a setup list is rendered: ``exec`` is the login-node script built by
# ``crewster exec``, ``job`` is the scheduler job script built by
# ``crewster submit``.
SetupTarget = Literal["exec", "job"]
_SETUP_TARGETS: tuple[SetupTarget, ...] = get_args(SetupTarget)

# The reserved ``on`` key of a setup item, and each of its values mapped to the
# targets an item with that value renders for. An item without ``on`` renders
# for both.
_SCOPE_KEY = "on"
_SETUP_SCOPES: dict[str, frozenset[SetupTarget]] = {
    "both": frozenset(_SETUP_TARGETS),
    **{target: frozenset({target}) for target in _SETUP_TARGETS},
}

SHELL_SPECIAL = set(";|&`$<>\\'\"\n ")


def _shown_name(name: str) -> str:
    """Return a name from the config as an error message may print it.

    A name is cut after its first ``=``, whitespace or shell special character.
    An assignment or a whole command line written where a name belongs, such as
    ``{"TOKEN=abc" = []}`` or ``{"login --password abc" = []}``, can hold a
    credential after that point.
    """
    for i, char in enumerate(name):
        if char == "=" or char.isspace() or char in SHELL_SPECIAL:
            return f"{name[: i + 1]}..."
    return name


def error_location(loc: tuple[int | str, ...]) -> str:
    """Join a pydantic error location with dots, such as ``slurm.partition``.

    Its parts include names from the config, so each is cut as ``_shown_name``
    describes.
    """
    return ".".join(_shown_name(str(part)) for part in loc)


def _validate_arg(arg: str, *, allow_space: bool = False) -> None:
    # ``allow_space`` is set for ``module`` / ``spack`` specs: a spec is one
    # logical unit that legitimately contains spaces (``boost@1.0 ~mpi
    # arch=...``), and each token is ``shlex.quote``d before reaching the
    # script, so the space cannot break out of its argument. The genuinely
    # dangerous metacharacters stay banned regardless.
    forbidden = SHELL_SPECIAL - {" "} if allow_space else SHELL_SPECIAL
    if bad := forbidden & set(arg):
        raise ValueError(f"Shell special characters not allowed: {bad}")


# Values rendered into a double-quoted shell context — ``export KEY="<value>"``
# in the job and exec scripts — must still permit remote parameter expansion
# (``${USER}``, ``${SLURM_CPUS_PER_TASK}``) yet admit no path to command
# execution. Inside double quotes the only execution vectors
# are command substitution (``$(`` / backtick), arithmetic expansion (``$((``),
# prompt re-expansion (``${x@P}``), and indirect expansion (``${!x}``); bash
# does NOT re-scan the result of a parameter expansion, so a value that merely
# contains ``$(...)`` as text stays inert without an ``@P`` trigger. A literal
# ``"`` or backslash would close or escape out of the quotes.
#
# A blocklist of ``$(`` / backtick is therefore insufficient: ``${x@P}`` can
# re-evaluate a payload assembled from other allowed values containing none of
# the blocked substrings. Instead, strip the only forms we want (simple
# ``$VAR`` / ``${VAR}`` references) and reject any residual ``$`` (rejected
# conservatively: a leftover ``$`` may begin a dangerous ``$``-form, and a
# bare literal ``$`` — inert but unneeded here — is not worth distinguishing),
# backtick, ``"``, backslash, newline, or NUL.
_SAFE_VAR_REF = re.compile(
    r"\$\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|\$(?P<bare>[A-Za-z_][A-Za-z0-9_]*)"
)
_DQ_FORBIDDEN = set('$`"\\\n\x00')


def _dq_forbidden_chars(value: str) -> set[str]:
    """Return the ``_DQ_FORBIDDEN`` characters in ``value``, leaving out its
    simple ``$VAR`` / ``${VAR}`` references."""
    return _DQ_FORBIDDEN & set(_SAFE_VAR_REF.sub("", value))


def _validate_dq_shell_value(value: str, label: str = "value") -> None:
    """Reject a double-quoted-context value that could execute a command.

    See the module comment above for why a whitelist (strip simple variable
    references, then forbid residual shell-active characters) is required
    rather than a blocklist of ``$(`` / backtick.

    The error shows ``label`` and the unsafe characters, not the whole value,
    because the value can be a credential.
    """
    if bad := _dq_forbidden_chars(value):
        raise ValueError(
            f"Unsafe characters in {label} (rendered in a double-quoted shell "
            f"context): {''.join(sorted(bad))!r}"
        )


def _validate_export_value(key: str, value: str) -> None:
    """Reject export values that could execute a command while still allowing
    simple variable references such as ``${SLURM_CPUS_PER_TASK}``. The error
    names the variable ``key``."""
    _validate_dq_shell_value(value, label=f"the value of {key}")


# POSIX environment variable name. A name that is not a valid shell identifier
# (``123FOO``, ``FOO-BAR``) would emit an ``export`` the remote shell rejects;
# reject it at config time so the failure is loud and local.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _validate_export_key(key: str) -> None:
    if not _ENV_NAME.match(key):
        raise ValueError(f"Invalid environment variable name: {_shown_name(key)!r}")


def _render_setup_item(cmd: str, args: SetupArgs) -> list[str]:
    """Validate one setup command and render it to shell lines.

    Item kinds:

    - ``{export = {KEY = "val"}}`` → one ``export KEY="val"`` line per entry
      (rendered in a double-quoted context and validated with
      ``_validate_export_value``).
    - ``{module = ...}`` / ``{spack = ...}`` → ``module load`` / ``spack load``.
    - ``{<cmd> = [args...]}`` → ``<cmd> <args...>`` — the safe escape hatch.
      Every token is metacharacter-validated and ``shlex.quote``d, so no shell
      control operator can originate from config.

    A table value is accepted only for ``export``; for any other command it is a
    configuration error rather than a silently mishandled item.

    An argument or export value can be a credential, so errors show at most the
    characters rejected in it. ``build_setup_commands`` adds the item's position
    and command name to each error.
    """
    _validate_arg(cmd)
    if cmd == "export":
        if not isinstance(args, dict):
            raise ValueError("requires a table of KEY = value pairs")
        lines = []
        for key, value in args.items():
            _validate_export_key(key)
            _validate_export_value(key, value)
            lines.append(f'export {key}="{value}"')
        return lines
    if isinstance(args, dict):
        # ValueError, not TypeError: the CLI reports invalid setup by catching
        # ValueError, so a TypeError would surface as a traceback.
        raise ValueError(  # noqa: TRY004
            "a table value is only allowed for 'export'"
        )
    allow_space = cmd in {"module", "spack"}
    # A bare string is the single-spec form for module / spack only; a
    # generic command takes an explicit argument list so token boundaries
    # are unambiguous (``"-s unlimited"`` would otherwise be one arg).
    if isinstance(args, str):
        if not allow_space:
            raise ValueError("requires a list of arguments, not a string")
        args_list = [args]
    else:
        args_list = args
    # Reject empty tokens rather than silently dropping them, so a typo like
    # ``["", "boost"]`` fails loudly instead of rendering a partial command.
    if any(not a for a in args_list):
        raise ValueError("has an empty argument")
    for a in args_list:
        _validate_arg(a, allow_space=allow_space)
    if cmd in {"module", "spack"}:
        # ``module load`` / ``spack load`` need an operand; an empty spec
        # would emit a bare ``load`` that errors on the remote, so reject it
        # rather than ship a malformed command.
        if not args_list:
            raise ValueError("requires a spec")
        quoted_args = " ".join(shlex.quote(a) for a in args_list)
        return [f"{cmd} load {quoted_args}"]
    parts = [shlex.quote(cmd)] + [shlex.quote(a) for a in args_list]
    return [" ".join(parts)]


# One parsed setup item: its 1-based position in the list, its ``on`` scope
# name, the targets that scope renders for, its command key and its args.
_ParsedItem = tuple[int, str, frozenset[SetupTarget], str, SetupArgs]


def _check_cross_scope_export_refs(parsed: list[_ParsedItem]) -> None:
    """Check export references across targets."""
    for target in _SETUP_TARGETS:
        exported_here: set[str] = set()
        exported_elsewhere: dict[str, list[str]] = {}
        for position, scope, targets, cmd, args in parsed:
            if cmd != "export":
                continue
            # _render_setup_item has already rejected a non-table export.
            assert isinstance(args, dict)
            renders_here = target in targets
            for key, value in args.items():
                if not renders_here:
                    exported_elsewhere.setdefault(key, []).append(
                        f"#{position} (on = {scope!r})"
                    )
                    continue
                for match in _SAFE_VAR_REF.finditer(value):
                    ref = match.group("braced") or match.group("bare")
                    # A self-reference (P = "/b:${P}") is meant to read P's
                    # prior value on each target, whatever set it, so another
                    # target's export of P is not what it depends on.
                    if (
                        ref != key
                        and ref in exported_elsewhere
                        and ref not in exported_here
                    ):
                        producers = ", ".join(exported_elsewhere[ref])
                        raise ValueError(
                            f"Setup is checked for both commands. Setup item "
                            f"#{position} (on = {scope!r}, export {key}) runs "
                            f"for {target!r} and references {match.group(0)}, "
                            f"but before it {ref} is exported only by items "
                            f"that do not run for {target!r}: {producers}. "
                            f"This reference is accepted on a command when "
                            f"some earlier export of {ref} also runs for that "
                            f"command, or when no earlier export sets {ref} "
                            f"at all."
                        )
                exported_here.add(key)


def build_setup_commands(setup: list[SetupItem], target: SetupTarget) -> list[str]:
    """Build the shell commands of a setup list for ``target``, in list order."""
    if target not in _SETUP_TARGETS:
        raise ValueError(f"Unknown setup target {target!r}: {_SETUP_TARGETS!r}")
    cmds: list[str] = []
    parsed: list[_ParsedItem] = []
    for position, item in enumerate(setup, start=1):
        scope = item.get(_SCOPE_KEY, "both")
        if not isinstance(scope, str) or scope not in _SETUP_SCOPES:
            allowed = ", ".join(repr(s) for s in _SETUP_SCOPES)
            got = repr(scope) if isinstance(scope, str) else f"a {type(scope).__name__}"
            raise ValueError(
                f"Setup item #{position}: 'on' must be one of {allowed}, got {got}"
            )
        targets = _SETUP_SCOPES[scope]
        command = {k: v for k, v in item.items() if k != _SCOPE_KEY}
        # A multi-key table would silently drop all but the first command; make
        # it an explicit error instead of guessing the author's intent.
        if len(command) != 1:
            raise ValueError(
                f"Setup item #{position} must have exactly one command key "
                f"besides 'on', got {[_shown_name(c) for c in sorted(command)]!r}"
            )
        cmd, args = next(iter(command.items()))
        try:
            rendered = _render_setup_item(cmd, args)
        except ValueError as e:
            raise ValueError(
                f"Setup item #{position} ({_shown_name(cmd)!r}): {e}"
            ) from e
        parsed.append((position, scope, targets, cmd, args))
        if target in targets:
            cmds.extend(rendered)
    _check_cross_scope_export_refs(parsed)
    return cmds


class ClusterConfig(BaseModel):
    """Cluster connection configuration.

    ``workdir`` can start with ``~`` and can contain ``$NAME`` / ``${NAME}``
    references. Their values come from the environment of commands run over SSH
    on the cluster, and an unset or empty one is an error.
    """

    model_config = ConfigDict(extra="forbid")

    host: str
    workdir: str
    scheduler: str = "slurm"


class EnvConfig(BaseModel):
    """Environment configuration.

    Environment setup is a single ordered ``setup`` list; commands render in
    list order, which is the one place execution order is declared.
    Each item is a table with one command key, such as
    ``{module = "gcc/14"}``, plus an optional ``on`` key choosing where it runs:
    ``on = "job"`` renders it only into the scheduler job script
    (``crewster submit``), ``on = "exec"`` only into the login-node script of
    ``crewster exec``, and ``on = "both"`` (the default) into both.
    ``extra="forbid"`` makes a removed bucket key (the former ``modules`` /
    ``spack`` / ``exports`` fields) fail loudly rather than be silently dropped
    — a silent drop would leave the environment unconfigured.
    """

    model_config = ConfigDict(extra="forbid")

    setup: list[SetupItem] = []

    def get_setup_commands(self, target: SetupTarget) -> list[str]:
        """Render the ordered setup list to shell commands for ``target``."""
        return build_setup_commands(self.setup, target)


class SyncConfig(BaseModel):
    """Sync configuration"""

    model_config = ConfigDict(extra="forbid")

    ignore: list[str] = []
    ignore_push: list[str] = []
    ignore_pull: list[str] = []
    compare: Literal["checksum", "timestamp"] = "checksum"
    pull_dir: str = ""


def _reject_directive_control_chars(value: str, label: str) -> None:
    """Reject newline / NUL — the only characters that break a scheduler
    directive (``#SBATCH`` / ``#PJM``) comment line into an executable
    script line. In-line shell metacharacters are inert on a ``#``-comment
    line, so unlike a double-quoted value (see ``_validate_dq_shell_value``)
    nothing else needs rejecting here."""
    if "\n" in value or "\x00" in value:
        raise ValueError(f"Newline and NUL characters are not allowed in {label}")


def _validate_submit_options(opts: list[str]) -> list[str]:
    """Reject only structurally unsafe characters in submit options."""
    for opt in opts:
        _reject_directive_control_chars(opt, "submit_options")
    return opts


class SlurmConfig(BaseModel):
    """Slurm job configuration"""

    model_config = ConfigDict(extra="forbid")

    options: dict[str, str | int] = {}
    submit_options: list[str] = []

    @field_validator("submit_options")
    @classmethod
    def check_submit_options(cls, v: list[str]) -> list[str]:
        return _validate_submit_options(v)

    @field_validator("options")
    @classmethod
    def check_options(cls, v: dict[str, str | int]) -> dict[str, str | int]:
        # ``options`` render into the job-script directive lines
        # (``#SBATCH --key=value``); a newline injects an executable script
        # line, exactly the hazard ``submit_options`` already guards against
        # (those are passed as submit-command argv, but share the same ban on
        # structural control chars). Both the key and a string value reach the
        # rendered line; an int value cannot carry control characters.
        for key, value in v.items():
            _reject_directive_control_chars(key, "slurm.options keys")
            if isinstance(value, str):
                _reject_directive_control_chars(value, "slurm.options values")
        return v


class PjmConfig(BaseModel):
    """PJM job configuration"""

    model_config = ConfigDict(extra="forbid")

    options: list[list[str]] = []
    submit_options: list[str] = []

    @field_validator("submit_options")
    @classmethod
    def check_submit_options(cls, v: list[str]) -> list[str]:
        return _validate_submit_options(v)

    @field_validator("options")
    @classmethod
    def check_options(cls, v: list[list[str]]) -> list[list[str]]:
        # Every inner-list element can reach a ``#PJM`` directive line; reject
        # the newline / NUL that would terminate the comment line. The renderer
        # currently emits only ``opt[0]`` / ``opt[1]``, but validating every
        # element matches ``submit_options``' policy and is conservative.
        for opt in v:
            for element in opt:
                _reject_directive_control_chars(element, "pjm.options elements")
        return v


class HpcConfig(BaseModel):
    """Combined HPC configuration.

    This model and every section model forbid extra keys, so an unknown
    section or a misspelled or outdated field fails validation instead of
    being dropped. A dropped key would run the job with a configuration other
    than the one written. Tables held as values rather than fields —
    ``slurm.options`` and each ``env.setup`` item, its ``export`` table
    included — have no fixed set of keys, so this check does not apply to
    them.
    """

    model_config = ConfigDict(extra="forbid")

    cluster: ClusterConfig
    env: EnvConfig = EnvConfig()
    sync: SyncConfig = SyncConfig()
    slurm: SlurmConfig = SlurmConfig()
    pjm: PjmConfig = PjmConfig()


def find_config(
    filenames: tuple[str, ...] = ("crewster.toml", "hpc.toml"),
) -> tuple[Path, str] | None:
    """Walk up from CWD to find a config file, like git finds .git.

    ``filenames`` are checked in priority order *at each directory level*
    during a single upward walk, so the nearest directory always wins and a
    distant-ancestor ``crewster.toml`` never shadows a nearer legacy
    ``hpc.toml``. Returns the resolved path together with the matched filename
    (so the caller can warn only when the legacy name was hit), or ``None``.
    """
    current = Path.cwd().resolve()
    while True:
        for name in filenames:
            candidate = current / name
            if candidate.is_file():
                return candidate, name
        parent = current.parent
        if parent == current:
            return None
        current = parent


def unknown_config_keys(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ``(location, message)`` for every unknown section in ``data``,
    and for every unknown key in a known section that is a table. The location
    comes from ``error_location`` and the message is pydantic's, as config loading
    reports them.

    Only keys the schema does not declare are reported. A missing required
    field or an invalid value is left out, so a partial template, such as one
    without ``cluster.workdir``, yields ``[]``. A section of the wrong type
    (``[[slurm]]``, say) is such an invalid value, and keys inside it are not
    inspected.
    """
    try:
        HpcConfig.model_validate(data)
    except ValidationError as e:
        return [
            (error_location(err["loc"]), err["msg"])
            for err in e.errors(include_url=False)
            if err["type"] == "extra_forbidden"
        ]
    return []


class ConfigManager:
    """TOML configuration file manager"""

    def load_config(self, path: Path) -> HpcConfig:
        """Load configuration from TOML file.

        The whole parsed document is validated as one ``HpcConfig``, so
        anything the schema does not accept, unknown keys included, raises
        ``ValidationError``.
        """
        if not path.exists():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))

        with open(path, "rb") as f:
            data = tomllib.load(f)

        return HpcConfig.model_validate(data)

    def generate_template(self, path: Path, scheduler: str = "slurm") -> None:
        """Generate template configuration file for the given scheduler.

        ``scheduler`` selects which scheduler-specific section is emitted.
        ``cluster.scheduler`` is written explicitly so the file is symmetric
        across schedulers even though ``ClusterConfig.scheduler`` defaults
        to ``"slurm"``.

        Unknown values raise ``ValueError`` rather than silently emitting a
        Slurm-shaped template, so library callers that bypass the CLI's
        ``SchedulerChoice`` constraint cannot slip through with a typo.
        """
        if scheduler not in {"slurm", "pjm"}:
            raise ValueError(f"Unknown scheduler: {scheduler!r}")
        if scheduler == "pjm":
            template = {
                "cluster": {
                    "host": "myhpc",
                    "workdir": "/scratch/${USER}/myproj",
                    "scheduler": "pjm",
                },
                "env": {
                    "setup": [
                        {"module": "gcc/12.2.0"},
                    ],
                },
                "sync": {
                    "ignore": ["crewster.toml", ".git"],
                    "ignore_push": [".crewster"],
                },
                "pjm": {
                    "submit_options": [],
                    "options": [
                        ["-L", "node=1"],
                        ["-L", "rscgrp=small"],
                        ["-L", "elapse=02:00:00"],
                        ["-g", "myaccount"],
                    ],
                },
            }
        else:
            template = {
                "cluster": {
                    "host": "myhpc",
                    "workdir": "/scratch/${USER}/myproj",
                    "scheduler": "slurm",
                },
                "env": {
                    "setup": [
                        {"module": "gcc/12.2.0"},
                        {"module": "cuda/12.2"},
                    ],
                },
                "sync": {
                    "ignore": ["crewster.toml", ".git"],
                    "ignore_push": [".crewster"],
                },
                "slurm": {
                    "submit_options": [],
                    "options": {
                        "partition": "gpu",
                        "time": "02:00:00",
                        "mem": "32G",
                        "gpus": 1,
                        "account": "myaccount",
                    },
                },
            }
        with open(path, "wb") as f:
            tomli_w.dump(template, f)
