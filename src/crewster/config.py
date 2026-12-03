"""Configuration management"""

import re
import shlex
import sys
import tomllib
from pathlib import Path
from typing import Literal, get_args

import tomli_w
from pydantic import BaseModel, ConfigDict, field_validator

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

# The reserved ``on`` key of a setup item, mapped to the targets it renders for.
# An item without ``on`` renders for both.
_SCOPE_KEY = "on"
_SETUP_SCOPES: dict[str, frozenset[SetupTarget]] = {
    "both": frozenset(_SETUP_TARGETS),
    **{target: frozenset({target}) for target in _SETUP_TARGETS},
}

SHELL_SPECIAL = set(";|&`$<>\\'\"\n ")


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
# in the job script and ``cd "<job_workdir>"`` — must still permit remote
# parameter expansion (``${USER}``, ``${SLURM_CPUS_PER_TASK}``) yet admit no
# path to command execution. Inside double quotes the only execution vectors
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


def _validate_dq_shell_value(value: str, label: str = "value") -> None:
    """Reject a double-quoted-context value that could execute a command.

    See the module comment above for why a whitelist (strip simple variable
    references, then forbid residual shell-active characters) is required
    rather than a blocklist of ``$(`` / backtick.
    """
    residual = _SAFE_VAR_REF.sub("", value)
    if bad := _DQ_FORBIDDEN & set(residual):
        raise ValueError(
            f"Unsafe characters in {label} (rendered in a double-quoted shell "
            f"context): {''.join(sorted(bad))!r} in {value!r}"
        )


def _validate_export_value(value: str) -> None:
    """Reject export values that could execute a command while still allowing
    simple variable references such as ``${SLURM_CPUS_PER_TASK}``."""
    _validate_dq_shell_value(value, label="export value")


# POSIX environment variable name. A name that is not a valid shell identifier
# (``123FOO``, ``FOO-BAR``) would emit an ``export`` the remote shell rejects;
# reject it at config time so the failure is loud and local.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _validate_export_key(key: str) -> None:
    if not _ENV_NAME.match(key):
        raise ValueError(f"Invalid environment variable name: {key!r}")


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
    """
    _validate_arg(cmd)
    if cmd == "export":
        if not isinstance(args, dict):
            raise ValueError(
                f"'export' requires a table of KEY = value pairs: {args!r}"
            )
        lines = []
        for key, value in args.items():
            _validate_export_key(key)
            _validate_export_value(value)
            lines.append(f'export {key}="{value}"')
        return lines
    if isinstance(args, dict):
        raise ValueError(
            f"A table value is only allowed for 'export', not {cmd!r}: {args!r}"
        )
    allow_space = cmd in {"module", "spack"}
    # A bare string is the single-spec form for module / spack only; a
    # generic command takes an explicit argument list so token boundaries
    # are unambiguous (``"-s unlimited"`` would otherwise be one arg).
    if isinstance(args, str):
        if not allow_space:
            raise ValueError(
                f"{cmd!r} requires a list of arguments, not a string: {args!r}"
            )
        args_list = [args]
    else:
        args_list = args
    # Reject empty tokens rather than silently dropping them, so a typo like
    # ``["", "boost"]`` fails loudly instead of rendering a partial command.
    if any(not a for a in args_list):
        raise ValueError(f"{cmd!r} has an empty argument: {args!r}")
    for a in args_list:
        _validate_arg(a, allow_space=allow_space)
    if cmd in {"module", "spack"}:
        # ``module load`` / ``spack load`` need an operand; an empty spec
        # would emit a bare ``load`` that errors on the remote, so reject it
        # rather than ship a malformed command.
        if not args_list:
            raise ValueError(f"{cmd!r} requires a spec: {args!r}")
        quoted_args = " ".join(shlex.quote(a) for a in args_list)
        return [f"{cmd} load {quoted_args}"]
    parts = [shlex.quote(cmd)] + [shlex.quote(a) for a in args_list]
    return [" ".join(parts)]


# One parsed setup item: its 1-based position in the list, its ``on`` scope
# name, the targets that scope renders for, its command key and its args.
_ParsedItem = tuple[int, str, frozenset[SetupTarget], str, SetupArgs]


def _check_cross_scope_export_refs(parsed: list[_ParsedItem]) -> None:
    """Reject an export reading a variable exported earlier only where it doesn't run.

    For each target, walk the ``export`` entries in the order they are emitted
    (items in list order, entries of one table in table order). An entry that
    renders for the target and references ``$X`` / ``${X}`` raises when ``X``
    was exported earlier only by entries that do not render for the target: on
    that target the reference would expand to whatever the shell already holds
    for ``X`` (from the node, or from an earlier non-export item), or, unless
    an earlier setup item enables ``set -u``, to empty, with no error. The
    message names items by position, scope and the referencing key, and quotes
    only the reference itself, never an exported value, so another entry's
    secret in the same table is not printed. A reference to the entry's own
    key (``P = "/b:${P}"``) is exempt, since it extends whatever value that key
    already has on each target; other references in the same value are still
    checked. Both targets are checked on every call, so whether a config raises
    does not depend on which target is being rendered.
    """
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
                    if (
                        ref != key
                        and ref in exported_elsewhere
                        and ref not in exported_here
                    ):
                        producers = ", ".join(exported_elsewhere[ref])
                        message = (
                            f"Setup is checked for both commands. Setup item "
                            f"#{position} (on = {scope!r}, export {key}) runs "
                            f"for {target!r} and references {match.group(0)}, "
                            f"but before it {ref} is exported only by items "
                            f"that do not run for {target!r}: {producers}. "
                            f"Give the referencing item the same 'on' as the "
                            f"item that exports {ref}, or export {ref} for both."
                        )
                        order = (
                            f"whatever supplies {ref} for {target!r} comes "
                            f"before it and those exports come after it, "
                            f"moving the supplier too if needed, splitting an "
                            f"export table into one item per entry if its "
                            f"entries need different positions, and keeping "
                            f"every moved item after the items it depends on"
                        )
                        if targets == {target}:
                            message += (
                                f" If the node or another setup item supplies "
                                f"{ref} for {target!r}, reorder the list "
                                f"instead so that {order}."
                            )
                        else:
                            # Reordering an item that also runs for the other
                            # target could break that target instead.
                            message += (
                                f" If the node or another setup item supplies "
                                f"{ref} for {target!r}, split the referencing "
                                f"item into one copy per command and reorder "
                                f"the {target!r} copy so that {order}."
                            )
                        raise ValueError(message)
                exported_here.add(key)


def build_setup_commands(setup: list[SetupItem], target: SetupTarget) -> list[str]:
    """Build the shell commands of an ordered setup list for one target.

    Each item has one command key ``{command: args}`` (see
    ``_render_setup_item`` for the kinds) and an optional ``on`` key: ``"job"``
    renders the item only for the job script, ``"exec"`` only for the
    ``crewster exec`` login-node script, and ``"both"`` (the default) for both.
    Items render in list order, so the config author controls execution order
    directly. Every item is validated whatever ``target`` is, so a malformed
    item fails on both commands; the list is then checked by
    ``_check_cross_scope_export_refs``, whose docstring states which exports it
    rejects.
    """
    if target not in _SETUP_TARGETS:
        raise ValueError(f"Unknown setup target {target!r}: {_SETUP_TARGETS!r}")
    cmds: list[str] = []
    parsed: list[_ParsedItem] = []
    for position, item in enumerate(setup, start=1):
        scope = item.get(_SCOPE_KEY, "both")
        # These two errors name the item by position (the key-count error also
        # lists its command keys, without ``on``) and never repeat the item,
        # so values unrelated to the error, such as another entry of an export
        # table, are not printed.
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
                f"besides 'on', got {sorted(command)!r}"
            )
        cmd, args = next(iter(command.items()))
        rendered = _render_setup_item(cmd, args)
        parsed.append((position, scope, targets, cmd, args))
        if target in targets:
            cmds.extend(rendered)
    _check_cross_scope_export_refs(parsed)
    return cmds


class ClusterConfig(BaseModel):
    """Cluster connection configuration"""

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
    ``crewster exec``, and ``on = "both"`` (the default) into both. Any other
    ``on`` value is rejected: by ``crewster exec`` and ``crewster submit`` when
    they render the setup list or, for a value the config schema does not
    accept (such as ``on = true``), by every command that loads the config.
    When the setup list is rendered, every item is validated for both
    commands. ``on`` is reserved and cannot name a command.

    An item must not run where an item it depends on does not. crewster checks
    this only for exports, one ``$VAR`` / ``${VAR}`` reference at a time: a
    reference in a ``KEY = value`` entry makes both commands reject the setup
    list when, for a command the entry runs for, ``VAR`` was exported earlier
    (in list order, and within one export table in table order) only by items
    that do not run for that command. A reference to the entry's own ``KEY``
    (``PATH = "/opt/bin:${PATH}"``) extends whatever value ``KEY`` already has
    on each command, so it never causes a rejection; other references in the
    same value are still checked. What a non-export item (``module``,
    ``spack``, ``source`` or another command) sets cannot be read from the
    config, so such an item neither causes nor prevents a rejection by this
    check.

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
    """Combined HPC configuration"""

    cluster: ClusterConfig
    env: EnvConfig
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


KNOWN_SECTIONS = {"cluster", "env", "sync", "slurm", "pjm"}


class ConfigManager:
    """TOML configuration file manager"""

    def load_config(self, path: Path) -> HpcConfig:
        """Load configuration from TOML file"""
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "rb") as f:
            data = tomllib.load(f)

        unknown = set(data.keys()) - KNOWN_SECTIONS
        for section in sorted(unknown):
            print(
                f"\033[33mWarning: unknown section [{section}] in {path}\033[0m",
                file=sys.stderr,
            )

        return HpcConfig(
            cluster=ClusterConfig(**data["cluster"]),
            env=EnvConfig(**data.get("env", {})),
            sync=SyncConfig(**data.get("sync", {})),
            slurm=SlurmConfig(
                options=data.get("slurm", {}).get("options", {}),
                submit_options=data.get("slurm", {}).get("submit_options", []),
            ),
            pjm=PjmConfig(
                options=data.get("pjm", {}).get("options", []),
                submit_options=data.get("pjm", {}).get("submit_options", []),
            ),
        )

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
