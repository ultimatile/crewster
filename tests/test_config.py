"""Config manager tests"""

import errno
import os
import tomllib
from pathlib import Path

import pytest
from config_fixtures import CLUSTER_FIELDS, CLUSTER_TOML, EXTRA_KEY_MESSAGE
from pydantic import ValidationError

from crewster.config import _SETUP_TARGETS as SETUP_TARGETS
from crewster.config import (
    ClusterConfig,
    ConfigManager,
    EnvConfig,
    HpcConfig,
    PjmConfig,
    SetupItem,
    SetupTarget,
    SlurmConfig,
    SyncConfig,
    _validate_dq_shell_value,
    build_setup_commands,
    error_location,
    find_config,
    unknown_config_keys,
)


def _load(temp_dir: Path, body: str) -> HpcConfig:
    """Load ``body`` as a config file."""
    config_path = temp_dir / "crewster.toml"
    config_path.write_text(body)
    return ConfigManager().load_config(config_path)


def _load_errors(temp_dir: Path, body: str) -> list[tuple[tuple, str]]:
    """Load ``body`` as a config file and return the ``(loc, type)`` of each
    validation error it raises."""
    with pytest.raises(ValidationError) as excinfo:
        _load(temp_dir, body)
    return [(e["loc"], e["type"]) for e in excinfo.value.errors()]


def _setup_error(config: EnvConfig, target: SetupTarget) -> str:
    """The message of the ValueError rendering ``config`` for ``target`` raises."""
    with pytest.raises(ValueError) as excinfo:
        config.get_setup_commands(target)
    return str(excinfo.value)


class TestDqShellValueValidator:
    """The shared validator guarding double-quoted shell contexts
    (`export KEY="..."`, `cd "..."`)."""

    @pytest.mark.parametrize(
        "value",
        [
            'a"; touch /tmp/pwned; echo "',  # quote breakout
            "$(touch /tmp/pwned)",  # command substitution
            "`touch /tmp/pwned`",  # backtick substitution
            "${BAR@P}",  # prompt re-expansion bypass
            "${!BAR}",  # indirect expansion
            "${BAR:-$(x)}",  # default-value form smuggling $(
            "$((1 + 1))",  # arithmetic expansion
            "a\nb",  # newline
            "a\x00b",  # NUL
            "a\\b",  # backslash escape
        ],
    )
    def test_rejects_unsafe(self, value):
        with pytest.raises(ValueError, match="Unsafe characters"):
            _validate_dq_shell_value(value)

    @pytest.mark.parametrize(
        "value",
        [
            "$HOME",
            "${USER}",
            "${SLURM_CPUS_PER_TASK}",
            "/scratch/${USER}/proj",
            "/scratch/user/proj",
            "02:00:00",
            "plain",
        ],
    )
    def test_allows_safe(self, value):
        _validate_dq_shell_value(value)  # must not raise


class TestErrorLocation:
    @pytest.mark.parametrize(
        ("loc", "expected"),
        [
            (("slurm", "partition"), "slurm.partition"),
            (("env", "setup", 0, "module", "str"), "env.setup.0.module.str"),
            (("env", "setup", 0, "T=abc", "str"), "env.setup.0.T=....str"),
            (("env", "T=abc=def"), "env.T=..."),
            (("=abc",), "=..."),
            (("T=",), "T=..."),
            (("slurm", "login --password abc"), "slurm.login ..."),
            (("a\tb",), "a\t..."),
            (("a;b",), "a;..."),
            (("",), ""),
        ],
    )
    def test_joins_parts_and_cuts_names(self, loc, expected):
        assert error_location(loc) == expected


class TestClusterConfig:
    def test_cluster_config_required_fields(self):
        config = ClusterConfig(host="myhpc", workdir="/scratch/user/proj")
        assert config.host == "myhpc"
        assert config.workdir == "/scratch/user/proj"

    def test_cluster_config_missing_host_raises(self):
        with pytest.raises(ValidationError):
            ClusterConfig.model_validate({"workdir": "/scratch/user/proj"})


class TestEnvConfig:
    def test_env_config_with_setup(self):
        config = EnvConfig(setup=[{"module": "gcc/12.2.0"}, {"spack": "cuda@12"}])
        assert len(config.setup) == 2

    def test_env_config_defaults(self):
        config = EnvConfig()
        assert config.setup == []

    def test_module_and_spack_render_load_commands(self):
        config = EnvConfig(setup=[{"module": "gcc/12.2.0"}, {"spack": "cuda@12"}])
        assert config.get_setup_commands("job") == [
            "module load gcc/12.2.0",
            "spack load cuda@12",
        ]

    def test_setup_preserves_list_order(self):
        # The single ordered list is the one place execution order is declared;
        # commands must render in exactly the authored order.
        config = EnvConfig(
            setup=[
                {"export": {"SPACK_ROOT": "/opt/spack"}},
                {"source": ["/opt/spack/share/spack/setup-env.sh"]},
                {"spack": "boost@1.86.0"},
                {"module": "gcc/12.2.0"},
            ]
        )
        assert config.get_setup_commands("job") == [
            'export SPACK_ROOT="/opt/spack"',
            "source /opt/spack/share/spack/setup-env.sh",
            "spack load boost@1.86.0",
            "module load gcc/12.2.0",
        ]

    def test_spack_spec_allows_spaces(self):
        # A spack spec is one logical unit that legitimately contains spaces
        # (version + variant + arch). It renders to a single quoted shell word,
        # which spack parses back into one spec.
        config = EnvConfig(
            setup=[{"spack": "boost@1.86.0 ~mpi arch=linux-rhel8-a64fx"}]
        )
        assert config.get_setup_commands("job") == [
            "spack load 'boost@1.86.0 ~mpi arch=linux-rhel8-a64fx'"
        ]

    def test_module_spec_allows_spaces(self):
        config = EnvConfig(setup=[{"module": "gcc 12.2.0"}])
        assert config.get_setup_commands("job") == ["module load 'gcc 12.2.0'"]

    def test_spack_still_rejects_dangerous_metacharacters(self):
        # The space relaxation must not relax the genuinely dangerous chars.
        config = EnvConfig(setup=[{"spack": "boost; rm -rf ~"}])
        with pytest.raises(ValueError, match="Shell special characters"):
            config.get_setup_commands("job")

    def test_generic_command_is_safe_escape_hatch(self):
        config = EnvConfig(setup=[{"ulimit": ["-s", "unlimited"]}])
        assert config.get_setup_commands("job") == ["ulimit -s unlimited"]

    def test_generic_command_no_args(self):
        config = EnvConfig(setup=[{"nvidia-smi": []}])
        assert config.get_setup_commands("job") == ["nvidia-smi"]

    @pytest.mark.parametrize("cmd", ["module", "spack"])
    def test_module_spack_empty_list_requires_spec(self, cmd):
        # An empty list would emit a bare `load` that errors remotely.
        config = EnvConfig(setup=[{cmd: []}])
        with pytest.raises(ValueError, match="requires a spec"):
            config.get_setup_commands("job")

    @pytest.mark.parametrize("cmd", ["module", "spack"])
    @pytest.mark.parametrize("spec", ["", ["", "boost@1.86.0"]])
    def test_module_spack_reject_empty_token(self, cmd, spec):
        # An empty token is rejected rather than silently dropped, so it cannot
        # render a partial command.
        config = EnvConfig(setup=[{cmd: spec}])
        with pytest.raises(ValueError, match="empty argument"):
            config.get_setup_commands("job")

    def test_generic_command_requires_list_not_string(self):
        # A bare string is the single-spec form for module / spack only; a
        # generic command must pass an explicit argument list.
        config = EnvConfig(setup=[{"source": "/path/setup-env.sh"}])
        with pytest.raises(ValueError, match="requires a list of arguments"):
            config.get_setup_commands("job")

    def test_generic_command_rejects_empty_token(self):
        config = EnvConfig(setup=[{"ulimit": ["-s", ""]}])
        with pytest.raises(ValueError, match="empty argument"):
            config.get_setup_commands("job")

    def test_generic_command_rejects_metacharacters(self):
        # The escape hatch quotes each token, but still bans control operators
        # so a shell metacharacter can never originate from config.
        config = EnvConfig(setup=[{"ulimit": ["-s; rm -rf ~"]}])
        with pytest.raises(ValueError, match="Shell special characters"):
            config.get_setup_commands("job")

    # --- export item ---------------------------------------------------------

    def test_export_item_generates_export_commands(self):
        config = EnvConfig(
            setup=[
                {"export": {"OMP_NUM_THREADS": "${SLURM_CPUS_PER_TASK}", "FOO": "bar"}}
            ]
        )
        cmds = config.get_setup_commands("job")
        assert 'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"' in cmds
        assert 'export FOO="bar"' in cmds

    @pytest.mark.parametrize("target", SETUP_TARGETS)
    def test_export_table_entries_render_in_written_order(self, target):
        config = EnvConfig(setup=[{"export": {"Z": "/shared", "A": "${Z}"}}])
        assert config.get_setup_commands(target) == [
            'export Z="/shared"',
            'export A="${Z}"',
        ]

    def test_export_allows_simple_variable_references(self):
        # Simple `$VAR` / `${VAR}` parameter references must survive — they are
        # the intended remote-expansion use case.
        config = EnvConfig(
            setup=[{"export": {"HOME_REF": "$HOME", "NESTED": "/scratch/${USER}/out"}}]
        )
        cmds = config.get_setup_commands("job")
        assert 'export HOME_REF="$HOME"' in cmds
        assert 'export NESTED="/scratch/${USER}/out"' in cmds

    def test_export_rejects_command_substitution_dollar(self):
        config = EnvConfig(setup=[{"export": {"FOO": "$(rm -rf /)"}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    def test_export_rejects_command_substitution_backtick(self):
        config = EnvConfig(setup=[{"export": {"FOO": "`rm -rf /`"}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    def test_export_rejects_double_quote_breakout(self):
        # The value is rendered inside `export KEY="<value>"`; a literal `"`
        # closes the quote and turns the rest into commands.
        config = EnvConfig(setup=[{"export": {"FOO": 'x"; touch /tmp/pwned; echo "'}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    def test_export_rejects_prompt_expansion(self):
        # `${VAR@P}` re-evaluates its value as a prompt string, performing
        # command substitution assembled from otherwise-allowed values.
        config = EnvConfig(setup=[{"export": {"FOO": "${BAR@P}"}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    def test_export_rejects_newline(self):
        config = EnvConfig(setup=[{"export": {"FOO": "a\nb"}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    def test_export_rejects_nul(self):
        config = EnvConfig(setup=[{"export": {"FOO": "a\x00b"}}])
        with pytest.raises(ValueError, match="Unsafe characters"):
            config.get_setup_commands("job")

    @pytest.mark.parametrize("key", ["FOO;BAR", "123FOO", "FOO-BAR", "FOO BAR", ""])
    def test_export_rejects_invalid_key(self, key):
        # An export name that is not a valid shell identifier would emit an
        # `export` the remote shell rejects, so reject it at config time.
        config = EnvConfig(setup=[{"export": {key: "value"}}])
        with pytest.raises(ValueError, match="Invalid environment variable name"):
            config.get_setup_commands("job")

    # --- clean-break rejections ---------------------------------------------

    @pytest.mark.parametrize("field", ["modules", "spack", "exports"])
    def test_old_bucket_keys_rejected(self, field):
        # The removed top-level buckets must fail loudly (extra="forbid"),
        # not be silently dropped into an empty environment.
        with pytest.raises(ValidationError):
            EnvConfig.model_validate({field: ["gcc/12.2.0"]})

    def test_bare_string_item_rejected(self):
        with pytest.raises(ValidationError):
            EnvConfig.model_validate({"setup": ["my_setup"]})

    def test_multi_key_item_rejected(self):
        config = EnvConfig(setup=[{"module": "gcc", "spack": "cuda"}])
        with pytest.raises(ValueError, match="exactly one command key"):
            config.get_setup_commands("job")

    def test_table_value_rejected_for_non_export(self):
        config = EnvConfig(setup=[{"module": {"foo": "bar"}}])
        with pytest.raises(ValueError, match="only allowed for 'export'"):
            config.get_setup_commands("job")

    def test_export_requires_table_value(self):
        config = EnvConfig(setup=[{"export": ["FOO=bar"]}])
        with pytest.raises(ValueError, match="requires a table"):
            config.get_setup_commands("job")


class TestSetupScope:
    """The optional ``on`` key selects where a setup item renders."""

    @pytest.mark.parametrize(
        ("on", "target", "rendered"),
        [
            (None, "exec", True),
            (None, "job", True),
            ("both", "exec", True),
            ("both", "job", True),
            ("exec", "exec", True),
            ("exec", "job", False),
            ("job", "exec", False),
            ("job", "job", True),
        ],
    )
    @pytest.mark.parametrize(
        ("command", "line"),
        [
            ({"module": "gcc/14"}, "module load gcc/14"),
            ({"export": {"OMP_NUM_THREADS": "8"}}, 'export OMP_NUM_THREADS="8"'),
        ],
        ids=["module", "export"],
    )
    def test_scope_matrix(self, on, target, rendered, command, line):
        item: SetupItem = dict(command)
        if on is not None:
            item["on"] = on
        cmds = EnvConfig(setup=[item]).get_setup_commands(target)
        assert cmds == ([line] if rendered else [])

    def test_unknown_target_rejected(self):
        with pytest.raises(ValueError, match="Unknown setup target 'submit'"):
            build_setup_commands([{"module": "gcc/14"}], "submit")  # type: ignore

    @pytest.mark.parametrize(
        ("item", "detail"),
        [
            ({"export": {"TOKEN": "s3cret"}, "on": "jobs"}, "got 'jobs'"),
            ({"export": {"TOKEN": "s3cret"}, "on": ["job"]}, "got a list"),
            (
                {"export": {"TOKEN": "s3cret"}, "module": "x", "on": "job"},
                "got ['export', 'module']",
            ),
        ],
    )
    def test_item_errors_do_not_print_other_entries(self, item, detail):
        config = EnvConfig(setup=[{"module": "gcc/14"}, item])
        message = _setup_error(config, "job")
        assert message.startswith("Setup item #2")
        assert detail in message
        assert "s3cret" not in message

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            (
                {"exports": {"TOKEN": "s3cret"}},
                "('exports'): a table value is only allowed for 'export'",
            ),
            (
                {"export": ["TOKEN=s3cret"]},
                "('export'): requires a table of KEY = value pairs",
            ),
            (
                {"export": "TOKEN=s3cret"},
                "('export'): requires a table of KEY = value pairs",
            ),
            (
                {"export": {"OK": "1", "TOKEN": "s3cret$(id)"}},
                (
                    "('export'): Unsafe characters in the value of TOKEN "
                    "(rendered in a double-quoted shell context): '$'"
                ),
            ),
            (
                {"export": {"A-B": "s3cret"}},
                "('export'): Invalid environment variable name: 'A-B'",
            ),
            (
                {"TOKEN": "s3cret"},
                "('TOKEN'): requires a list of arguments, not a string",
            ),
            ({"curl": ["s3cret", ""]}, "('curl'): has an empty argument"),
            (
                {"curl": ["s3cret;"]},
                "('curl'): Shell special characters not allowed: {';'}",
            ),
            ({"module": []}, "('module'): requires a spec"),
            # A name that holds an assignment or a command line is cut.
            (
                {"export TOKEN=s3cret": []},
                "('export ...'): Shell special characters not allowed: {' '}",
            ),
            (
                {"login --password s3cret": []},
                "('login ...'): Shell special characters not allowed: {' '}",
            ),
            (
                {"TOKEN=s3cret=": "x"},
                "('TOKEN=...'): requires a list of arguments, not a string",
            ),
            (
                {"export": {"TOKEN=s3cret": "x"}},
                "('export'): Invalid environment variable name: 'TOKEN=...'",
            ),
            (
                {"TOKEN=s3cret": [], "module": "x"},
                (
                    "must have exactly one command key besides 'on', "
                    "got ['TOKEN=...', 'module']"
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("on", ["both", "exec", "job"])
    @pytest.mark.parametrize("target", SETUP_TARGETS)
    def test_command_errors_name_the_item_without_its_values(
        self, command, expected, on, target
    ):
        config = EnvConfig(
            setup=[{"module": "gcc/14"}, {**command, "on": on}, {"module": "cuda"}]
        )
        assert _setup_error(config, target) == f"Setup item #2 {expected}"

    def test_on_key_position_does_not_matter(self):
        config = EnvConfig(setup=[{"on": "job", "module": "gcc/14"}])
        assert config.get_setup_commands("job") == ["module load gcc/14"]
        assert config.get_setup_commands("exec") == []

    def test_mixed_scopes_keep_list_order_per_target(self):
        config = EnvConfig(
            setup=[
                {"module": "a", "on": "job"},
                {"module": "b", "on": "exec"},
                {"module": "c"},
                {"module": "d", "on": "job"},
                {"module": "e", "on": "both"},
            ]
        )
        assert config.get_setup_commands("job") == [
            "module load a",
            "module load c",
            "module load d",
            "module load e",
        ]
        assert config.get_setup_commands("exec") == [
            "module load b",
            "module load c",
            "module load e",
        ]

    def test_without_on_both_targets_render_the_same(self):
        setup = [
            {"module": "gcc/14"},
            {"source": ["/opt/env.sh"]},
            {"export": {"A": "/x", "B": "${A}/lib:${B}"}},
        ]
        expected = [
            "module load gcc/14",
            "source /opt/env.sh",
            'export A="/x"',
            'export B="${A}/lib:${B}"',
        ]
        config = EnvConfig(setup=setup)
        assert config.get_setup_commands("exec") == expected
        assert config.get_setup_commands("job") == expected

    _BAD_ON = "'on' must be one of 'both', 'exec', 'job'"
    _KEY_COUNT = "exactly one command key besides 'on'"

    @pytest.mark.parametrize(
        ("setup", "match"),
        [
            ([{"module": "gcc/14", "on": "jobs"}], _BAD_ON),
            ([{"module": "gcc/14", "on": ""}], _BAD_ON),
            ([{"module": "gcc/14", "on": "Job"}], _BAD_ON),
            ([{"module": "gcc/14", "on": ["job"]}], _BAD_ON),
            ([{"module": "gcc/14", "on": {"a": "b"}}], _BAD_ON),
            pytest.param([{"on": ["x"]}], _BAD_ON, id="on-reserved-as-command-name"),
            pytest.param([{"on": "job"}], _KEY_COUNT, id="no-command-key"),
            pytest.param(
                [{"module": "a", "spack": "b", "on": "job"}],
                _KEY_COUNT,
                id="two-command-keys",
            ),
            pytest.param(
                [{"export": {"1BAD": "x"}, "on": "job"}],
                "Invalid environment variable name",
                id="job-only-item-validated",
            ),
            pytest.param(
                [{"export": {"1BAD": "x"}, "on": "exec"}],
                "Invalid environment variable name",
                id="exec-only-item-validated",
            ),
            pytest.param(
                [
                    {"export": {"CUQUANTUM_ROOT": "/opt/cuquantum"}, "on": "job"},
                    {
                        "export": {
                            "LD_LIBRARY_PATH": "${CUQUANTUM_ROOT}/lib:${LD_LIBRARY_PATH}"
                        }
                    },
                ],
                r"\$\{CUQUANTUM_ROOT\}",
                id="self-reference-does-not-exempt-other-references",
            ),
            pytest.param(
                [
                    {"export": {"CUQUANTUM_ROOT": "/opt/cuquantum"}, "on": "job"},
                    {
                        "export": {
                            "LD_LIBRARY_PATH": "${LD_LIBRARY_PATH}:${CUQUANTUM_ROOT}/lib"
                        }
                    },
                ],
                r"\$\{CUQUANTUM_ROOT\}",
                id="self-reference-first-does-not-exempt-later-references",
            ),
            pytest.param(
                [
                    {"export": {"A": "/x"}, "on": "job"},
                    {"export": {"B": "${A}", "A": "/shared"}},
                ],
                r"\$\{A\}",
                id="in-table-assignment-after-reference",
            ),
            pytest.param(
                [
                    {"export": {"A": "/x"}, "on": "job"},
                    {"export": {"B": "${A}"}, "on": "exec"},
                ],
                r"\$\{A\}",
                id="single-scope-consumer-of-other-scope-producer",
            ),
            pytest.param(
                [
                    {"export": {"X": "/x"}, "on": "job"},
                    {"module": "y", "on": "exec"},
                    {"export": {"B": "${X}"}},
                ],
                r"\$\{X\}",
                id="module-in-between-does-not-clear-the-check",
            ),
        ],
    )
    @pytest.mark.parametrize("target", SETUP_TARGETS)
    def test_rejected(self, setup, match, target):
        """Every rejection holds for both targets, including items that the
        target does not render."""
        with pytest.raises(ValueError, match=match):
            EnvConfig(setup=setup).get_setup_commands(target)


class TestCrossScopeExportRefs:
    """An export that reads a variable exported only for another target."""

    @pytest.mark.parametrize("producer_on", ["job", "exec"])
    @pytest.mark.parametrize("ref", ["${A}", "$A"])
    @pytest.mark.parametrize("target", SETUP_TARGETS)
    def test_reference_to_other_target_export_rejected(self, producer_on, ref, target):
        config = EnvConfig(
            setup=[
                {"export": {"A": "/x", "TOKEN": "s3cret"}, "on": producer_on},
                {"export": {"B": f"{ref}/lib"}},
            ]
        )
        other = "exec" if producer_on == "job" else "job"
        message = _setup_error(config, target)
        assert f"#2 (on = 'both', export B) runs for '{other}'" in message
        assert f"references {ref}," in message
        assert "checked for both commands" in message
        assert f"#1 (on = '{producer_on}')" in message
        assert (
            "This reference is accepted on a command when some earlier export "
            "of A also runs for that command, or when no earlier export sets A "
            "at all"
        ) in message
        assert "s3cret" not in message and "/x" not in message

    def test_error_lists_every_out_of_scope_producer(self):
        config = EnvConfig(
            setup=[
                {"export": {"A": "one"}, "on": "exec"},
                {"export": {"A": "two"}, "on": "exec"},
                {"export": {"B": "${A}"}, "on": "job"},
            ]
        )
        message = _setup_error(config, "job")
        assert "#1 (on = 'exec'), #2 (on = 'exec')" in message

    @pytest.mark.parametrize(
        "setup",
        [
            pytest.param(
                [
                    {"export": {"P": "/a:${P}"}, "on": "job"},
                    {"export": {"P": "/b:${P}"}},
                ],
                id="self-reference",
            ),
            pytest.param(
                [{"export": {"A": "/x"}}, {"export": {"B": "${A}"}, "on": "job"}],
                id="producer-in-both-scopes",
            ),
            pytest.param(
                [
                    {"export": {"A": "/x"}, "on": "job"},
                    {"export": {"B": "${A}"}, "on": "job"},
                ],
                id="consumer-shares-producer-scope",
            ),
            pytest.param(
                [
                    {
                        "export": {"OMP_NUM_THREADS": "${SLURM_CPUS_PER_TASK}"},
                        "on": "job",
                    },
                    {"export": {"SLURM_CPUS_PER_TASK": "1"}, "on": "exec"},
                ],
                id="reference-placed-before-other-scope-export",
            ),
            pytest.param(
                [{"module": "x", "on": "job"}, {"export": {"B": "${X}"}}],
                id="module-set-variable-is-not-tracked",
            ),
            pytest.param(
                [
                    {"export": {"A": "/j"}, "on": "job"},
                    {"export": {"A": "/e"}, "on": "exec"},
                    {"export": {"B": "${A}"}},
                ],
                id="each-target-sets-it",
            ),
            pytest.param(
                [
                    {"export": {"A": "/x"}, "on": "job"},
                    {"export": {"A": "/shared", "B": "${A}"}},
                ],
                id="in-table-assignment-first",
            ),
            pytest.param(
                [{"export": {"B": "${A}"}}, {"export": {"A": "/x"}, "on": "job"}],
                id="later-out-of-scope-assignment",
            ),
            pytest.param(
                [{"export": {"B": "${USER}"}, "on": "job"}],
                id="never-exported",
            ),
        ],
    )
    @pytest.mark.parametrize("target", SETUP_TARGETS)
    def test_accepted(self, setup, target):
        EnvConfig(setup=setup).get_setup_commands(target)


class TestSlurmConfig:
    def test_slurm_config_default_options(self):
        config = SlurmConfig()
        assert config.options == {}
        assert config.submit_options == []

    def test_slurm_config_with_options(self):
        config = SlurmConfig(
            options={"partition": "gpu", "time": "02:00:00", "gpus": 1}
        )
        assert config.options["partition"] == "gpu"
        assert config.options["gpus"] == 1

    def test_slurm_config_with_submit_options(self):
        config = SlurmConfig(submit_options=["--export=ALL"])
        assert config.submit_options == ["--export=ALL"]

    def test_slurm_config_rejects_newline_in_submit_options(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            SlurmConfig(submit_options=["--opt\nmalicious"])

    def test_slurm_config_rejects_nul_in_submit_options(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            SlurmConfig(submit_options=["--opt\x00malicious"])

    def test_slurm_config_rejects_newline_in_option_value(self):
        # options render into `#SBATCH --key=value` directive lines; a newline
        # in the value injects an executable script line.
        with pytest.raises(ValueError, match="Newline and NUL"):
            SlurmConfig(options={"partition": "gpu\ntouch /tmp/pwned"})

    def test_slurm_config_rejects_newline_in_option_key(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            SlurmConfig(options={"part\nition": "gpu"})

    def test_slurm_config_rejects_nul_in_option_value(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            SlurmConfig(options={"partition": "gpu\x00x"})

    def test_slurm_config_allows_int_option_value(self):
        # int values cannot carry control chars; the validator must skip them.
        config = SlurmConfig(options={"nodes": 1, "time": "02:00:00"})
        assert config.options["nodes"] == 1


class TestPjmConfig:
    def test_pjm_config_defaults(self):
        config = PjmConfig()
        assert config.options == []
        assert config.submit_options == []

    def test_pjm_config_with_submit_options(self):
        config = PjmConfig(submit_options=["--no-check-directory"])
        assert config.submit_options == ["--no-check-directory"]

    def test_pjm_config_rejects_newline_in_submit_options(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            PjmConfig(submit_options=["--opt\nmalicious"])

    def test_pjm_config_rejects_newline_in_option_element(self):
        # Each inner-list element can reach a `#PJM` directive line.
        with pytest.raises(ValueError, match="Newline and NUL"):
            PjmConfig(options=[["-L", "node=1\ntouch /tmp/pwned"]])

    def test_pjm_config_rejects_nul_in_option_element(self):
        with pytest.raises(ValueError, match="Newline and NUL"):
            PjmConfig(options=[["-L", "node=1\x00x"]])

    def test_pjm_config_allows_normal_options(self):
        config = PjmConfig(options=[["-L", "node=1"], ["-g", "myaccount"]])
        assert config.options[0] == ["-L", "node=1"]


class TestHpcConfig:
    def test_hpc_config_combines_all(self):
        config = HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(setup=[{"module": "gcc/12.2.0"}]),
            slurm=SlurmConfig(options={"partition": "gpu"}),
        )
        assert config.cluster.host == "myhpc"
        assert config.slurm.options["partition"] == "gpu"

    def test_hpc_config_env_defaults_to_empty(self):
        config = HpcConfig.model_validate({"cluster": CLUSTER_FIELDS})
        assert config.env.setup == []


@pytest.mark.parametrize(
    ("model", "valid"),
    [
        (ClusterConfig, CLUSTER_FIELDS),
        (EnvConfig, {}),
        (SyncConfig, {}),
        (SlurmConfig, {}),
        (PjmConfig, {}),
        (HpcConfig, {"cluster": CLUSTER_FIELDS}),
    ],
)
def test_config_models_forbid_extra_keys(model, valid):
    """Every config model rejects an undeclared key, independent of the
    loader."""
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate({**valid, "stray": 1})
    assert [(e["loc"], e["type"]) for e in excinfo.value.errors()] == [
        (("stray",), "extra_forbidden")
    ]


class TestUnknownConfigKeys:
    def test_reports_only_unknown_keys_among_other_errors(self):
        """Unknown keys are reported even when the data also has a missing
        field and an invalid value, and those other errors are left out."""
        data = {
            "cluster": {"host": "h", "scheduler": "slurm"},
            "env": {"setup": [{"module": "g", "on": True}]},
            "slurm": {"partition": "gpu", "options": {"x": "y"}},
            "custom": {"a": 1},
        }
        assert sorted(unknown_config_keys(data)) == [
            ("custom", EXTRA_KEY_MESSAGE),
            ("slurm.partition", EXTRA_KEY_MESSAGE),
        ]

    def test_partial_template_has_no_unknown_keys(self):
        assert unknown_config_keys({"cluster": {"host": "h"}}) == []

    def test_keys_inside_wrong_type_section_are_not_inspected(self):
        """``[[slurm]]`` is an invalid value for ``slurm``, so the stray key
        inside it is a type error, not an unknown key."""
        data = {"cluster": CLUSTER_FIELDS, "slurm": [{"partition": "gpu"}]}
        assert unknown_config_keys(data) == []


class TestConfigManager:
    def test_load_config_from_toml(self, temp_dir):
        config_path = temp_dir / "crewster.toml"
        config_path.write_text("""
[cluster]
host = "myhpc"
workdir = "/scratch/user/proj"

[env]
setup = [
    { module = "gcc/12.2.0" },
    { spack = "cuda@12" },
]

[slurm.options]
partition = "gpu"
time = "02:00:00"
mem = "32G"
gpus = 1
""")
        manager = ConfigManager()
        config = manager.load_config(config_path)

        assert config.cluster.host == "myhpc"
        assert config.cluster.workdir == "/scratch/user/proj"
        assert len(config.env.setup) == 2
        assert config.slurm.options["partition"] == "gpu"
        assert config.slurm.options["time"] == "02:00:00"
        assert config.slurm.options["mem"] == "32G"
        assert config.slurm.options["gpus"] == 1

    def test_load_pjm_config_with_submit_options(self, temp_dir):
        config_path = temp_dir / "crewster.toml"
        config_path.write_text("""
[cluster]
host = "myhpc"
workdir = "/scratch/user/proj"
scheduler = "pjm"

[pjm]
options = [["-L", "node=12"], ["-s"]]
submit_options = ["--no-check-directory"]
""")
        manager = ConfigManager()
        config = manager.load_config(config_path)

        assert config.pjm.submit_options == ["--no-check-directory"]
        assert config.pjm.options == [["-L", "node=12"], ["-s"]]

    def test_load_slurm_config_with_submit_options(self, temp_dir):
        config_path = temp_dir / "crewster.toml"
        config_path.write_text("""
[cluster]
host = "myhpc"
workdir = "/scratch/user/proj"

[slurm]
submit_options = ["--export=ALL"]

[slurm.options]
partition = "gpu"
""")
        manager = ConfigManager()
        config = manager.load_config(config_path)

        assert config.slurm.submit_options == ["--export=ALL"]
        assert config.slurm.options["partition"] == "gpu"

    @pytest.mark.parametrize(
        ("body", "loc"),
        [
            (CLUSTER_TOML + "shceduler = 'pjm'\n", ("cluster", "shceduler")),
            (CLUSTER_TOML + "[sync]\nignroe = ['.git']\n", ("sync", "ignroe")),
            (CLUSTER_TOML + "[slurm]\npartition = 'gpu'\n", ("slurm", "partition")),
            (CLUSTER_TOML + "[pjm]\nrscgrp = 'small'\n", ("pjm", "rscgrp")),
            (CLUSTER_TOML + "[env]\nmodules = ['gcc']\n", ("env", "modules")),
            (CLUSTER_TOML + "[sync.foo]\nbar = 1\n", ("sync", "foo")),
            (CLUSTER_TOML + "[custom]\nnote = 'x'\n", ("custom",)),
            ("scheduler = 'pjm'\n" + CLUSTER_TOML, ("scheduler",)),
        ],
    )
    def test_load_config_rejects_unknown_key(self, temp_dir, body, loc):
        """An unknown key in any section, a stray subtable, an unknown
        top-level section, and a bare top-level key each fail at their own
        location instead of being dropped."""
        assert _load_errors(temp_dir, body) == [(loc, "extra_forbidden")]

    def test_load_config_rejects_legacy_slurm_top_level_keys(self, temp_dir):
        """The pre-``options`` [slurm] layout fails on every key it moved."""
        errors = _load_errors(
            temp_dir,
            CLUSTER_TOML
            + "[slurm]\npartition = 'gpu'\ntime = '02:00:00'\nmem = '32G'\ngpus = 1\n",
        )
        assert {loc for loc, _ in errors} == {
            ("slurm", "partition"),
            ("slurm", "time"),
            ("slurm", "mem"),
            ("slurm", "gpus"),
        }

    def test_load_config_keeps_free_form_maps_open(self, temp_dir):
        """``slurm.options`` keys and ``env.setup`` command keys are values,
        not fields, so names the schema does not declare still load."""
        config = _load(
            temp_dir,
            CLUSTER_TOML + "[env]\nsetup = [{mycmd = ['--flag']}]\n"
            "[slurm.options]\nmail-type = 'END'\n",
        )
        assert config.slurm.options == {"mail-type": "END"}
        assert config.env.setup == [{"mycmd": ["--flag"]}]

    def test_load_config_without_env_section(self, temp_dir):
        config = _load(temp_dir, CLUSTER_TOML + "[sync]\nignore = ['.git']\n")
        assert config.env.setup == []
        assert config.sync.ignore == [".git"]

    def test_load_config_without_cluster_section(self, temp_dir):
        assert _load_errors(temp_dir, "[env]\nsetup = []\n") == [
            (("cluster",), "missing")
        ]

    def test_load_config_file_not_found(self):
        manager = ConfigManager()
        with pytest.raises(FileNotFoundError) as excinfo:
            manager.load_config(Path("/nonexistent/crewster.toml"))
        # The error names the file and carries a reason, as one from open() would.
        assert excinfo.value.filename == "/nonexistent/crewster.toml"
        assert excinfo.value.errno == errno.ENOENT
        assert excinfo.value.strerror == os.strerror(errno.ENOENT)

    def test_load_config_invalid_toml(self, temp_dir):
        config_path = temp_dir / "crewster.toml"
        config_path.write_text("invalid toml [[[")
        manager = ConfigManager()
        with pytest.raises(tomllib.TOMLDecodeError):
            manager.load_config(config_path)

    def test_generate_template(self, temp_dir):
        manager = ConfigManager()
        config_path = temp_dir / "crewster.toml"
        manager.generate_template(config_path)

        assert config_path.exists()
        content = config_path.read_text()
        assert "[cluster]" in content
        assert "[env]" in content
        assert "[slurm.options]" in content

    def test_generate_template_pjm(self, temp_dir):
        """``scheduler="pjm"`` emits a PJM-shaped template."""
        manager = ConfigManager()
        config_path = temp_dir / "crewster.toml"
        manager.generate_template(config_path, scheduler="pjm")

        assert config_path.exists()
        content = config_path.read_text()
        assert "[cluster]" in content
        assert 'scheduler = "pjm"' in content
        assert "[pjm]" in content
        assert "[slurm" not in content

        # Round-trip through load_config so the dispatch path is exercised.
        loaded = manager.load_config(config_path)
        assert loaded.cluster.scheduler == "pjm"
        assert loaded.pjm.options
        assert loaded.slurm.options == {}

    def test_generate_template_rejects_unknown_scheduler(self, temp_dir):
        """Library-level guard against bypassing the CLI's enum constraint."""
        manager = ConfigManager()
        config_path = temp_dir / "crewster.toml"
        with pytest.raises(ValueError, match="Unknown scheduler"):
            manager.generate_template(config_path, scheduler="lsf")
        assert not config_path.exists()

    def test_generate_template_slurm_includes_explicit_scheduler_field(self, temp_dir):
        """``scheduler="slurm"`` writes the field explicitly even though it is
        the ``ClusterConfig`` default, so the file is symmetric across
        schedulers."""
        manager = ConfigManager()
        config_path = temp_dir / "crewster.toml"
        manager.generate_template(config_path, scheduler="slurm")

        content = config_path.read_text()
        assert 'scheduler = "slurm"' in content


class TestFindConfig:
    def test_find_config_in_cwd(self, temp_dir, monkeypatch):
        (temp_dir / "crewster.toml").write_text("[cluster]\nhost='x'\nworkdir='/'")
        monkeypatch.chdir(temp_dir)
        result = find_config()
        assert result == ((temp_dir / "crewster.toml").resolve(), "crewster.toml")

    def test_find_config_in_parent(self, temp_dir, monkeypatch):
        (temp_dir / "crewster.toml").write_text("[cluster]\nhost='x'\nworkdir='/'")
        child = temp_dir / "runs" / "bench1"
        child.mkdir(parents=True)
        monkeypatch.chdir(child)
        result = find_config()
        assert result == ((temp_dir / "crewster.toml").resolve(), "crewster.toml")

    def test_find_config_returns_none(self, temp_dir, monkeypatch):
        monkeypatch.chdir(temp_dir)
        result = find_config()
        assert result is None

    def test_find_config_reports_legacy_name(self, temp_dir, monkeypatch):
        # The legacy name is still discovered, and the matched filename is
        # surfaced so the caller can emit a deprecation warning.
        (temp_dir / "hpc.toml").write_text("[cluster]\nhost='x'\nworkdir='/'")
        monkeypatch.chdir(temp_dir)
        result = find_config()
        assert result == ((temp_dir / "hpc.toml").resolve(), "hpc.toml")

    def test_find_config_prefers_crewster_in_same_dir(self, temp_dir, monkeypatch):
        (temp_dir / "crewster.toml").write_text("x")
        (temp_dir / "hpc.toml").write_text("x")
        monkeypatch.chdir(temp_dir)
        assert find_config() == (
            (temp_dir / "crewster.toml").resolve(),
            "crewster.toml",
        )

    def test_find_config_nearest_dir_wins(self, temp_dir, monkeypatch):
        # A distant-ancestor crewster.toml must not shadow a nearer hpc.toml:
        # nearest directory wins, preserving the git-like discovery invariant.
        (temp_dir / "crewster.toml").write_text("x")
        child = temp_dir / "sub"
        child.mkdir()
        (child / "hpc.toml").write_text("x")
        monkeypatch.chdir(child)
        result = find_config()
        assert result == ((child / "hpc.toml").resolve(), "hpc.toml")
