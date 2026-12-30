"""Job manager tests"""

import os
import stat
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from cluster_fixtures import FAILING_CAT, FAKE_CLUSTER
from rejection_fixtures import (
    PJSTAT_ID_REJECTION_STDERR,
    SACCT_ID_REJECTION_STDERR,
    make_ssh_failure,
)

from crewster.config import ClusterConfig, EnvConfig, HpcConfig, PjmConfig, SlurmConfig
from crewster.job import JobManager, JobStatus, _extract_prologue_directives
from crewster.run import RunConfig
from crewster.scheduler import JobDetail, JobIdRejectedError, SchedulerError
from crewster.ssh import SSHError, SSHManager


@pytest.fixture
def mock_ssh_manager():
    return MagicMock(spec=SSHManager)


@pytest.fixture
def sample_config():
    return HpcConfig(
        cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
        env=EnvConfig(setup=[{"module": "gcc/12.2.0"}]),
        slurm=SlurmConfig(
            options={"partition": "gpu", "time": "02:00:00", "mem": "32G", "gpus": 1}
        ),
    )


@pytest.fixture
def pjm_config():
    return HpcConfig(
        cluster=ClusterConfig(
            host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
        ),
        env=EnvConfig(),
        pjm=PjmConfig(options=[["-L", "node=1"]]),
    )


def _make_run(cmd: str = "echo hi") -> RunConfig:
    return RunConfig(run_id="test_run", cmd=cmd, status="pending")


def _render_script(manager: JobManager, cmd: str = "echo hi", **kwargs: Path) -> str:
    """Render the job script for ``cmd``. ``kwargs`` can hold ``cwd_relative``;
    without it, the default of ``_render_job_script`` applies."""
    return manager._render_job_script(_make_run(cmd), **kwargs)


def _submit_job_script(manager: JobManager, cmd: str = "echo hi") -> str:
    """Submit ``cmd`` through the legacy ``submit_job`` and return the job script
    it sent. ``manager`` needs a mocked ``ssh_manager``."""
    run_command = manager.ssh_manager.run_command
    run_command.return_value = MagicMock(stdout="12345678\n")
    manager.submit_job(cmd)
    return run_command.call_args.kwargs["input_text"]


class TestJobStatus:
    def test_job_status_values(self):
        assert JobStatus.PENDING.value == "PENDING"
        assert JobStatus.RUNNING.value == "RUNNING"
        assert JobStatus.COMPLETED.value == "COMPLETED"
        assert JobStatus.FAILED.value == "FAILED"


class TestJobManagerInit:
    def test_init_with_ssh_and_config(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        assert manager.ssh_manager == mock_ssh_manager
        assert manager.config == sample_config


class TestJobManagerSubmit:
    def test_submit_job_returns_job_id(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")

        job_id = manager.submit_job("python train.py")
        assert job_id == "12345678"

    def test_submit_job_uses_sbatch_parsable(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")

        manager.submit_job("python train.py")
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "sbatch"
        assert "--parsable" in call_args.args[1]

    def test_submit_job_includes_pjm_submit_options(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(
                options=[["-L", "node=12"]],
                submit_options=["--no-check-directory"],
            ),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout="[INFO] PJM 0000 pjsub Job 12345678 submitted.\n"
        )

        manager.submit_job("python train.py")
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "pjsub"
        assert "--no-check-directory" in call_args.args[1]

    def test_submit_job_creates_run_dir_before_submission(self, mock_ssh_manager):
        # The rendered script's ``-o`` / ``--output=`` directives point
        # under ``<workdir>/.crewster/runs/job/``; the scheduler must be able
        # to open those paths, so the directory has to exist when pjsub /
        # sbatch consumes the script.
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout="[INFO] PJM 0000 pjsub Job 12345678 submitted.\n"
        )

        manager.submit_job("python train.py")

        calls = mock_ssh_manager.run_command.call_args_list
        mkdir_idx = next((i for i, c in enumerate(calls) if c.args[0] == "mkdir"), None)
        submit_idx = next(
            (i for i, c in enumerate(calls) if c.args[0] == "pjsub"), None
        )
        assert mkdir_idx is not None, "submit_job must mkdir -p its run_dir"
        assert submit_idx is not None, "submit_job must invoke pjsub"
        # Ordering matters: pjsub opens the directives' output paths,
        # so the directory must exist before pjsub runs.
        assert mkdir_idx < submit_idx
        assert calls[mkdir_idx].args[1] == [
            "-p",
            "/scratch/user/proj/.crewster/runs/job",
        ]

    def test_submit_job_creates_run_dir_before_submission_slurm(self, mock_ssh_manager):
        # Same pair-invariant as the PJM variant: the contract holds for
        # every scheduler the legacy path can target, not only PJM.
        config = HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(),
            slurm=SlurmConfig(options={"partition": "gpu"}),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")

        manager.submit_job("python train.py")

        calls = mock_ssh_manager.run_command.call_args_list
        mkdir_idx = next((i for i, c in enumerate(calls) if c.args[0] == "mkdir"), None)
        submit_idx = next(
            (i for i, c in enumerate(calls) if c.args[0] == "sbatch"), None
        )
        assert mkdir_idx is not None and submit_idx is not None
        assert mkdir_idx < submit_idx
        assert calls[mkdir_idx].args[1] == [
            "-p",
            "/scratch/user/proj/.crewster/runs/job",
        ]

    def test_submit_job_includes_slurm_submit_options(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(),
            slurm=SlurmConfig(
                options={"partition": "gpu"},
                submit_options=["--export=ALL"],
            ),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")

        manager.submit_job("python train.py")
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "sbatch"
        assert "--parsable" in call_args.args[1]
        assert "--export=ALL" in call_args.args[1]

    def test_submit_run_includes_pjm_submit_options(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(
                options=[["-L", "node=12"]],
                submit_options=["--no-check-directory"],
            ),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout="[INFO] PJM 0000 pjsub Job 12345678 submitted.\n"
        )
        manager.submit_run(_make_run("python train.py"))

        # Last run_command call is the submit
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "pjsub"
        assert "--no-check-directory" in call_args.args[1]

    def test_submit_run_creates_run_dir_before_submission(self, mock_ssh_manager):
        # Pair-invariant: every submission path's rendered script directs
        # the scheduler's stdout/stderr under ``run_dir``, so ``run_dir``
        # must exist before the scheduler is invoked. Asserting the mkdir
        # call protects the pair from regressing in either submission
        # path.
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout="[INFO] PJM 0000 pjsub Job 12345678 submitted.\n"
        )
        manager.submit_run(_make_run())

        calls = mock_ssh_manager.run_command.call_args_list
        mkdir_idx = next((i for i, c in enumerate(calls) if c.args[0] == "mkdir"), None)
        submit_idx = next(
            (i for i, c in enumerate(calls) if c.args[0] == "pjsub"), None
        )
        assert mkdir_idx is not None, "submit_run must mkdir -p its run_dir"
        assert submit_idx is not None, "submit_run must invoke pjsub"
        assert mkdir_idx < submit_idx
        assert calls[mkdir_idx].args[1] == [
            "-p",
            "/scratch/user/proj/.crewster/runs/test_run",
        ]

    def test_submit_run_creates_run_dir_before_submission_slurm(self, mock_ssh_manager):
        # Pair-invariant holds for Slurm submissions too.
        config = HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(),
            slurm=SlurmConfig(options={"partition": "gpu"}),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")
        manager.submit_run(_make_run())

        calls = mock_ssh_manager.run_command.call_args_list
        mkdir_idx = next((i for i, c in enumerate(calls) if c.args[0] == "mkdir"), None)
        submit_idx = next(
            (i for i, c in enumerate(calls) if c.args[0] == "sbatch"), None
        )
        assert mkdir_idx is not None and submit_idx is not None
        assert mkdir_idx < submit_idx
        assert calls[mkdir_idx].args[1] == [
            "-p",
            "/scratch/user/proj/.crewster/runs/test_run",
        ]

    def test_submit_run_includes_slurm_submit_options(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(),
            slurm=SlurmConfig(
                options={"partition": "gpu"},
                submit_options=["--export=ALL"],
            ),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="12345678\n")
        manager.submit_run(_make_run("python train.py"))

        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "sbatch"
        assert "--parsable" in call_args.args[1]
        assert "--export=ALL" in call_args.args[1]


class TestJobManagerStatus:
    def test_get_job_status_completed(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="COMPLETED\n")

        status = manager.get_job_status("12345678")
        assert status == JobStatus.COMPLETED

    def test_get_job_status_running(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="RUNNING\n")

        status = manager.get_job_status("12345678")
        assert status == JobStatus.RUNNING

    def test_get_job_status_uses_sacct(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="COMPLETED\n")

        manager.get_job_status("12345678")
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "sacct"
        assert "12345678" in call_args.args[1]
        assert "--noheader" in call_args.args[1]

    def test_get_job_status_raises_scheduler_error_on_empty_output(
        self, mock_ssh_manager, sample_config
    ):
        # Boundary pin: the SchedulerError raised by parse_status reaches
        # JobManager's public API unchanged (no conversion to a different
        # type). Since SchedulerError is an SSHError subclass, the three
        # transient-handling callers still catch it via `except SSHError`.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="")

        with pytest.raises(SchedulerError):
            manager.get_job_status("12345678")
        # Slurm has no fallback command, so the absence surfaces after a
        # single status call rather than triggering a second round-trip.
        assert mock_ssh_manager.run_command.call_count == 1

    def test_get_job_status_pjm_falls_back_to_history_on_empty_active_view(
        self, mock_ssh_manager, pjm_config
    ):
        # Issue #24: a PJM job that aged out of the active pjstat view may
        # still be recoverable from the history (-H) view. get_job_status
        # tries the fallback only after the primary returns no data row.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=pjm_config)
        mock_ssh_manager.run_command.side_effect = [
            MagicMock(stdout=""),  # active view: aged out -> SchedulerError
            MagicMock(stdout="JOB_ID     ST  EC  SN\n12345678   EXT 0   0\n"),
        ]

        status = manager.get_job_status("12345678")
        assert status == JobStatus.COMPLETED
        assert mock_ssh_manager.run_command.call_count == 2
        fallback_call = mock_ssh_manager.run_command.call_args_list[1]
        assert fallback_call.args[0] == "pjstat"
        assert "-H" in fallback_call.args[1]

    def test_get_job_status_pjm_raises_when_history_also_empty(
        self, mock_ssh_manager, pjm_config
    ):
        # Never-indexed / never-submitted: neither view has a row, so the
        # absence still surfaces as SchedulerError for wait_for_job's
        # bounded-retry budget to terminate.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=pjm_config)
        mock_ssh_manager.run_command.side_effect = [
            MagicMock(stdout=""),
            MagicMock(stdout=""),
        ]

        with pytest.raises(SchedulerError):
            manager.get_job_status("12345678")
        assert mock_ssh_manager.run_command.call_count == 2

    def test_get_job_status_pjm_history_fallback_fails_closed_on_jid_mismatch(
        self, mock_ssh_manager, pjm_config
    ):
        # Fail-closed guard: if the -H view's column layout drifts so the
        # first column is not the requested jid, the fallback parse finds
        # no matching row and raises SchedulerError rather than mapping an
        # unrelated column to a bogus terminal status.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=pjm_config)
        mock_ssh_manager.run_command.side_effect = [
            MagicMock(stdout=""),
            MagicMock(stdout="JOB_ID     ST  EC  SN\n99999999   EXT 0   0\n"),
        ]

        with pytest.raises(SchedulerError):
            manager.get_job_status("12345678")

    def test_get_job_status_pjm_fallback_command_failure_surfaces_scheduler_error(
        self, mock_ssh_manager, pjm_config
    ):
        # If the fallback command itself exits non-zero (an unknown/expired
        # job id), run_command raises a generic SSHError. get_job_status
        # must re-surface the original SchedulerError so wait_for_job's
        # bounded budget still applies; a leaked generic SSHError would be
        # retried without bound and hang the caller.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=pjm_config)
        mock_ssh_manager.run_command.side_effect = [
            MagicMock(stdout=""),  # active view: no row -> SchedulerError
            SSHError("pjstat -H exited non-zero"),  # history view: command error
        ]

        with pytest.raises(SchedulerError):
            manager.get_job_status("12345678")
        assert mock_ssh_manager.run_command.call_count == 2


class TestJobManagerIdRejection:
    """Scheduler-side rejection of the job-id argument itself
    (https://github.com/ultimatile/crewster/issues/50).

    stderr fixtures are the verbatim rejections recorded on real clusters.
    Classification must be signature-matched: a generic SSHError (transport
    failure) keeps propagating unchanged so wait_for_job's unbounded
    transient retry and the CLI's failure visibility are preserved."""

    def test_get_job_status_slurm_rejection_raises_rejected_error(
        self, mock_ssh_manager, sample_config
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = make_ssh_failure(
            SACCT_ID_REJECTION_STDERR
        )

        with pytest.raises(JobIdRejectedError) as exc_info:
            manager.get_job_status("r1")
        # The structured stderr and exit code travel with the classified error
        # so callers keep the scheduler's diagnostic without message parsing.
        assert exc_info.value.stderr == SACCT_ID_REJECTION_STDERR
        assert exc_info.value.returncode == 1

    def test_get_job_status_pjm_rejection_skips_history_fallback(
        self, mock_ssh_manager, pjm_config
    ):
        # Rejection is deterministic (the id itself is bad), not absence
        # lag, so the -H history view must not be consulted: it would
        # reject the same id with the same error.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=pjm_config)
        mock_ssh_manager.run_command.side_effect = make_ssh_failure(
            PJSTAT_ID_REJECTION_STDERR, cmd="pjstat r1"
        )

        with pytest.raises(JobIdRejectedError):
            manager.get_job_status("r1")
        assert mock_ssh_manager.run_command.call_count == 1

    def test_get_job_detail_slurm_rejection_raises_rejected_error(
        self, mock_ssh_manager, sample_config
    ):
        # On Slurm the detail command runs before any status query in the
        # CLI status path, so it is the first place a rejected id lands.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = make_ssh_failure(
            SACCT_ID_REJECTION_STDERR
        )

        with pytest.raises(JobIdRejectedError):
            manager.get_job_detail("r1")

    def test_wait_for_job_terminates_immediately_on_rejection(
        self, mock_ssh_manager, sample_config, monkeypatch
    ):
        # A recognized rejection is deterministic, so wait_for_job must
        # return UNKNOWN on the first poll instead of burning the
        # max_missing_polls budget (10 polls with adaptive backoff).
        import time

        monkeypatch.setattr(time, "sleep", lambda _: None)
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = make_ssh_failure(
            SACCT_ID_REJECTION_STDERR
        )

        status = manager.wait_for_job("r1", interval=0)
        assert status == JobStatus.UNKNOWN
        assert mock_ssh_manager.run_command.call_count == 1

    @pytest.mark.parametrize("method", ["get_job_status", "get_job_detail"])
    def test_non_matching_ssherror_propagates_unchanged(
        self, mock_ssh_manager, sample_config, method
    ):
        # A transport failure must stay a plain SSHError: reclassifying it
        # would misreport an outage as job absence.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        original = SSHError(
            "SSH command failed (exit 255): sacct -j 12345",
            stderr="ssh: connect to host cluster port 22: Connection refused\n",
        )
        mock_ssh_manager.run_command.side_effect = original

        with pytest.raises(SSHError) as exc_info:
            getattr(manager, method)("12345")
        assert exc_info.value is original
        assert not isinstance(exc_info.value, SchedulerError)

    def test_ssherror_without_stderr_propagates_unchanged(
        self, mock_ssh_manager, sample_config
    ):
        # SSHError.stderr defaults to None; classification must tolerate it.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = SSHError("boom")

        with pytest.raises(SSHError) as exc_info:
            manager.get_job_status("12345")
        assert not isinstance(exc_info.value, SchedulerError)


class TestJobManagerDetail:
    def test_get_job_detail_slurm_invokes_sacct_and_returns_detail(
        self, mock_ssh_manager, sample_config
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout=(
                "12345|COMPLETED|0:0|00:01:23||16Gn\n"
                "12345.batch|COMPLETED|0:0|00:01:23|1024K|16Gn\n"
            )
        )

        details = manager.get_job_detail("12345")
        assert details == [
            JobDetail(
                job_id="12345",
                state="COMPLETED",
                exit_code="0:0",
                elapsed="00:01:23",
                max_rss="1024K",
                req_mem="16Gn",
            )
        ]
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "sacct"
        assert "-P" in call_args.args[1]

    def test_get_job_detail_pjm_returns_none_without_ssh_call(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)

        assert manager.get_job_detail("12345") is None
        mock_ssh_manager.run_command.assert_not_called()


class TestJobManagerTemplate:
    def test_render_job_script(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        script = _render_script(manager, "python train.py")

        assert "#!/bin/bash" in script
        assert "#SBATCH --partition=gpu" in script
        assert "#SBATCH --time=02:00:00" in script
        assert "#SBATCH --mem=32G" in script
        assert "#SBATCH --job-name=test_run" in script
        assert "python train.py" in script

    @staticmethod
    def _scoped_config():
        return HpcConfig(
            cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
            env=EnvConfig(
                setup=[
                    {"module": "jobonly", "on": "job"},
                    {"module": "execonly", "on": "exec"},
                    {"module": "shared"},
                ]
            ),
        )

    def test_render_job_script_skips_exec_scoped_setup(self, mock_ssh_manager):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=self._scoped_config())
        script = _render_script(manager)
        assert "module load jobonly" in script
        assert "module load shared" in script
        assert "execonly" not in script
        assert script.index("module load jobonly") < script.index("module load shared")

    def test_legacy_submit_job_skips_exec_scoped_setup(self, mock_ssh_manager):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=self._scoped_config())
        script = _submit_job_script(manager)
        assert "module load jobonly" in script
        assert "module load shared" in script
        assert "execonly" not in script
        assert script.index("module load jobonly") < script.index("module load shared")

    def test_render_job_script_default_cwd(self, mock_ssh_manager, sample_config):
        """Default cwd_relative=Path('.') uses workdir as job working directory"""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        script = _render_script(manager)
        assert "cd /scratch/user/proj ||" in script

    def test_render_job_script_with_subdirectory(self, mock_ssh_manager, sample_config):
        """cwd_relative appends subdirectory to workdir for job cd"""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        script = _render_script(manager, cwd_relative=Path("runs/bench1"))
        assert "cd /scratch/user/proj/runs/bench1 ||" in script
        # Output paths still use base workdir
        assert "--output=/scratch/user/proj/.crewster/runs/test_run" in script

    def test_submit_run_looks_up_a_variable_once(
        self, mock_ssh_manager: MagicMock, sample_config: HpcConfig
    ) -> None:
        sample_config.cluster.workdir = "/scratch/${USER}/proj"
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        # The value of USER, and also the job ID that sbatch prints.
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="77\n")

        manager.submit_run(_make_run())

        run_dir = "/scratch/77/proj/.crewster/runs/test_run"
        write_script = 'tmp=$(mktemp "$1.XXXXXX") && cat > "$tmp" && mv "$tmp" "$1"'
        assert [c.args for c in mock_ssh_manager.run_command.call_args_list] == [
            ("printenv", ["USER"]),
            ("mkdir", ["-p", run_dir]),
            ("sh", ["-c", write_script, "sh", f"{run_dir}/job.sh"]),
            ("sbatch", ["--parsable", f"{run_dir}/job.sh"]),
        ]

    @pytest.mark.parametrize("submit", [_render_script, _submit_job_script])
    def test_unsafe_workdir_is_rejected(
        self,
        mock_ssh_manager: MagicMock,
        sample_config: HpcConfig,
        submit: Callable[[JobManager], str],
    ) -> None:
        sample_config.cluster.workdir = "/scratch/$(id)/proj"
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with pytest.raises(ValueError, match="unsupported characters"):
            submit(manager)
        mock_ssh_manager.run_command.assert_not_called()

    def test_render_job_script_pjm_emits_pjm_output_directives(self, mock_ssh_manager):
        """PJM jobs must emit ``#PJM -o`` / ``#PJM -e`` for the bookkeeping
        output paths, not the Slurm-shaped ``--output=`` / ``--error=``
        that pjsub does not honor."""
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=12"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        script = _render_script(manager)

        assert "#PJM -o /scratch/user/proj/.crewster/runs/test_run/job.out" in script
        assert "#PJM -e /scratch/user/proj/.crewster/runs/test_run/job.err" in script
        # Disconfirming: the Slurm-shaped forms (the original bug) must
        # not leak into a PJM-rendered script.
        assert "--output=" not in script
        assert "--error=" not in script


class TestJobScriptWrite:
    """How ``submit_run`` writes the job script on the remote host, whose side
    the scripts in ``fake_cluster`` run here."""

    @pytest.fixture
    def manager(
        self,
        monkeypatch: pytest.MonkeyPatch,
        sample_config: HpcConfig,
        tmp_path: Path,
    ) -> JobManager:
        monkeypatch.setenv("PATH", str(FAKE_CLUSTER), prepend=os.pathsep)
        sample_config.cluster.workdir = str(tmp_path / "my proj")
        sample_config.env = EnvConfig(setup=[{"export": {"TOKEN": "s3ntinel"}}])
        return JobManager(ssh_manager=SSHManager(host="myhpc"), config=sample_config)

    @pytest.fixture
    def script_path(self, manager: JobManager) -> Path:
        return Path(manager.workdir) / ".crewster" / "runs" / "test_run" / "job.sh"

    @pytest.fixture
    def umask_022(self) -> Iterator[None]:
        """The umask that lets every user read new files."""
        previous = os.umask(0o022)
        yield
        os.umask(previous)

    @pytest.fixture
    def failing_cat(self, manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
        # After ``manager``, which puts the stand-in cluster first in PATH.
        monkeypatch.setenv("PATH", str(FAILING_CAT), prepend=os.pathsep)

    def test_script_arrives_unchanged(
        self, manager: JobManager, script_path: Path
    ) -> None:
        cmd = ": 'é \"$HOME\" `date` \\n'\n"
        assert manager.submit_run(_make_run(cmd)) == "77"
        assert script_path.read_text() == _render_script(manager, cmd)

    @pytest.mark.usefixtures("umask_022")
    def test_only_the_owner_can_read_the_script(
        self, manager: JobManager, script_path: Path
    ) -> None:
        """https://github.com/ultimatile/crewster/issues/83"""
        manager.submit_run(_make_run())
        assert stat.S_IMODE(script_path.stat().st_mode) == 0o600
        # Nothing is left beside the script but the output of the job.
        assert {p.name for p in script_path.parent.iterdir()} == {
            "job.sh",
            "job-77.out",
        }

    @pytest.mark.usefixtures("umask_022", "failing_cat")
    def test_only_the_owner_can_read_the_file_before_the_script_is_in_it(
        self, manager: JobManager
    ) -> None:
        with pytest.raises(SSHError, match="output mode 600"):
            manager.submit_run(_make_run())

    @pytest.mark.usefixtures("umask_022")
    def test_existing_script_is_replaced(
        self, manager: JobManager, script_path: Path
    ) -> None:
        script_path.parent.mkdir(parents=True)
        script_path.write_text("old")
        with script_path.open() as opened_before:
            manager.submit_run(_make_run())
            assert opened_before.read() == "old"
        assert script_path.read_text() == _render_script(manager)
        assert stat.S_IMODE(script_path.stat().st_mode) == 0o600

    @pytest.mark.usefixtures("failing_cat")
    def test_failed_write_does_not_print_the_script(
        self, manager: JobManager, script_path: Path
    ) -> None:
        """https://github.com/ultimatile/crewster/issues/71"""
        assert "s3ntinel" in _render_script(manager)
        with pytest.raises(SSHError, match="cat: write error") as excinfo:
            manager.submit_run(_make_run())
        assert "s3ntinel" not in str(excinfo.value)
        assert not script_path.exists()


class TestJobManagerGetJobOutput:
    """Path resolution in ``get_job_output`` routes through
    ``scheduler.output_path`` so PJM (fixed names) and Slurm
    (``job-<id>`` names) both work."""

    def test_pjm_uses_fixed_filename(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="hello\n")

        out = manager.get_job_output("test_run", "12345678")

        assert out == "hello\n"
        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[0] == "cat"
        assert call_args.args[1] == [
            "/scratch/user/proj/.crewster/runs/test_run/job.out"
        ]

    def test_pjm_error_flag_uses_err_extension(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="oops\n")

        manager.get_job_output("test_run", "12345678", error=True)

        call_args = mock_ssh_manager.run_command.call_args
        assert call_args.args[1] == [
            "/scratch/user/proj/.crewster/runs/test_run/job.err"
        ]

    def test_inner_scheduler_error_does_not_mask_original_no_such_file(
        self, mock_ssh_manager, sample_config
    ):
        # Regression guard: when ``cat`` raises "No such file" and the
        # inner status probe raises SchedulerError (job not yet indexed),
        # the existing ``except SSHError: pass`` swallows the inner
        # SchedulerError (subclass of SSHError) and re-raises the original
        # cat error. The user must see the original missing-file
        # diagnostic, not the inner accounting-not-ready one.
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = [
            SSHError(
                "SSH command failed (exit 1): cat /scratch/user/proj/.crewster/runs/test_run/job-12345678.out\n"
                "stderr:\ncat: No such file or directory"
            ),
            MagicMock(stdout=""),  # status probe; parse_status raises SchedulerError
        ]

        with pytest.raises(SSHError) as exc_info:
            manager.get_job_output("test_run", "12345678")
        assert "No such file" in str(exc_info.value)
        assert not isinstance(exc_info.value, SchedulerError)


class TestJobManagerTailJobOutput:
    def _running_status(self):
        return MagicMock(stdout="RUNNING\n")

    def _completed_status(self):
        return MagicMock(stdout="COMPLETED\n")

    def test_tail_job_output_active_uses_tail_F(self, mock_ssh_manager, sample_config):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = self._running_status()
        mock_ssh_manager.run_streaming.return_value = 0

        rc = manager.tail_job_output("run_id", "12345678")

        assert rc == 0
        mock_ssh_manager.run_streaming.assert_called_once_with(
            "tail",
            ["-F", "/scratch/user/proj/.crewster/runs/run_id/job-12345678.out"],
        )

    def test_tail_job_output_terminal_falls_back_to_get_job_output(
        self, mock_ssh_manager, sample_config, capsys
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        # First call: status=COMPLETED (terminal). Second call: cat output.
        mock_ssh_manager.run_command.side_effect = [
            self._completed_status(),
            MagicMock(stdout="final job output\n"),
        ]

        rc = manager.tail_job_output("run_id", "12345678")

        assert rc == 0
        mock_ssh_manager.run_streaming.assert_not_called()
        captured = capsys.readouterr()
        assert captured.out == "final job output\n"

    def test_tail_job_output_unknown_status_streams(
        self, mock_ssh_manager, sample_config
    ):
        """SSHError on get_job_status falls through to tail -F (safe-side default)."""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = SSHError("transient ssh failure")
        mock_ssh_manager.run_streaming.return_value = 0

        rc = manager.tail_job_output("run_id", "12345678")

        assert rc == 0
        mock_ssh_manager.run_streaming.assert_called_once()

    def test_tail_job_output_error_flag_uses_err_extension(
        self, mock_ssh_manager, sample_config
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = self._running_status()
        mock_ssh_manager.run_streaming.return_value = 0

        manager.tail_job_output("run_id", "12345678", error=True)

        call_args = mock_ssh_manager.run_streaming.call_args
        assert call_args.args[0] == "tail"
        assert call_args.args[1] == [
            "-F",
            "/scratch/user/proj/.crewster/runs/run_id/job-12345678.err",
        ]

    def test_tail_job_output_returns_streaming_exit_code(
        self, mock_ssh_manager, sample_config
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = self._running_status()
        mock_ssh_manager.run_streaming.return_value = 130  # Ctrl-C exit code

        rc = manager.tail_job_output("run_id", "12345678")
        assert rc == 130

    def test_tail_job_output_pjm_uses_fixed_filename(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=1"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        # ``pjstat -v --choose jid,st,ec,sn`` emits a header row followed
        # by one data row per job. A non-terminal ST makes
        # ``tail_job_output`` take the streaming path rather than falling
        # back to ``get_job_output``.
        mock_ssh_manager.run_command.return_value = MagicMock(
            stdout="JOB_ID ST EC SN\n12345678 RUN 0 0\n"
        )
        mock_ssh_manager.run_streaming.return_value = 0

        rc = manager.tail_job_output("test_run", "12345678")

        assert rc == 0
        mock_ssh_manager.run_streaming.assert_called_once_with(
            "tail",
            ["-F", "/scratch/user/proj/.crewster/runs/test_run/job.out"],
        )


class TestExtractPrologueDirectives:
    """Helper that hoists scheduler directives from user-supplied script content."""

    def test_empty_content(self):
        directives, body = _extract_prologue_directives("", "#SBATCH")
        assert directives == []
        assert body == ""

    def test_shebang_only(self):
        directives, body = _extract_prologue_directives("#!/bin/bash\n", "#SBATCH")
        assert directives == []
        assert body == ""

    def test_shebang_dropped_with_body(self):
        content = "#!/bin/bash\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        assert body == "echo hi\n"

    def test_no_shebang_no_directives_unchanged(self):
        directives, body = _extract_prologue_directives("echo hi\n", "#SBATCH")
        assert directives == []
        assert body == "echo hi\n"

    def test_extracts_slurm_directive_after_shebang(self):
        content = "#!/bin/bash\n#SBATCH --array=1-10%5\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == ["#SBATCH --array=1-10%5"]
        assert body == "echo hi\n"

    def test_extracts_pjm_directive(self):
        content = '#!/bin/bash\n#PJM -L "node=4"\n#PJM -j\necho pjm\n'
        directives, body = _extract_prologue_directives(content, "#PJM")
        assert directives == ['#PJM -L "node=4"', "#PJM -j"]
        assert body == "echo pjm\n"

    def test_pjm_prefix_does_not_match_sbatch_lines(self):
        content = "#PJM -L node=4\n#SBATCH --array=1-5\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#PJM")
        assert directives == ["#PJM -L node=4"]
        # `#SBATCH ...` is a non-directive comment for the PJM matcher and
        # stays in the body. Prologue scan continues past it.
        assert body == "#SBATCH --array=1-5\necho hi\n"

    def test_directive_after_first_executable_not_hoisted(self):
        # Mirrors scheduler behavior: once an executable line is seen,
        # subsequent #SBATCH lines are ignored.
        content = "#!/bin/bash\necho before\n#SBATCH --array=1-5\necho after\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        assert body == "echo before\n#SBATCH --array=1-5\necho after\n"

    def test_heredoc_directive_lookalike_not_hoisted(self):
        content = "#!/bin/bash\ncat <<EOF\n#SBATCH --bogus=1\nEOF\necho done\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        # `cat <<EOF` is the first executable line; everything after it is
        # preserved verbatim, including the directive-look-alike heredoc body.
        assert body == "cat <<EOF\n#SBATCH --bogus=1\nEOF\necho done\n"

    def test_blank_lines_between_directives_preserved(self):
        content = (
            "#!/bin/bash\n"
            "\n"
            "#SBATCH --partition=gpu\n"
            "\n"
            "#SBATCH --time=01:00:00\n"
            "echo hi\n"
        )
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == ["#SBATCH --partition=gpu", "#SBATCH --time=01:00:00"]
        # Blank lines between hoisted directives are kept in body — they are
        # comments to the scheduler and do not terminate the prologue scan.
        assert body == "\n\necho hi\n"

    def test_non_directive_comment_preserved_in_prologue(self):
        # A `# regular comment` line does not terminate the prologue scan,
        # but it is also not a directive — it stays in the body.
        content = "#!/bin/bash\n# user explanation\n#SBATCH --partition=gpu\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == ["#SBATCH --partition=gpu"]
        assert body == "# user explanation\necho hi\n"

    def test_indented_directive_not_hoisted(self):
        # Schedulers require column-zero `#SBATCH`; an indented line is
        # not a directive, and being non-blank-non-column-zero-comment
        # it also terminates the prologue scan.
        content = "#!/bin/bash\n  #SBATCH --partition=gpu\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        assert body == "  #SBATCH --partition=gpu\necho hi\n"

    def test_indented_comment_terminates_prologue(self):
        # An indented `# comment` is bash-style comment but not a
        # column-zero comment; the schedulers stop scanning at this
        # line, so a directive following it is not hoisted (matching
        # what `sbatch script.sh` standalone would do).
        content = "#!/bin/bash\n  # indented comment\n#SBATCH --array=1-5\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        assert body == "  # indented comment\n#SBATCH --array=1-5\necho hi\n"

    def test_whitespace_only_line_terminates_prologue(self):
        # A line containing only whitespace (not a true `\n`-only blank)
        # is treated as scan-terminating, matching the schedulers'
        # column-sensitive prologue rule.
        content = "#!/bin/bash\n   \n#SBATCH --array=1-5\necho hi\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == []
        assert body == "   \n#SBATCH --array=1-5\necho hi\n"

    def test_crlf_blank_line_kept_in_prologue(self):
        # Truly-blank lines (`\n` or `\r\n`) do not terminate the scan.
        content = "#!/bin/bash\r\n\r\n#SBATCH --array=1-5\r\necho hi\r\n"
        directives, body = _extract_prologue_directives(content, "#SBATCH")
        assert directives == ["#SBATCH --array=1-5"]
        assert body == "\r\necho hi\r\n"

    def test_no_trailing_newline_preserved(self):
        directives, body = _extract_prologue_directives("echo hi", "#SBATCH")
        assert directives == []
        assert body == "echo hi"


class TestJobManagerHoistsUserDirectives:
    def test_render_hoists_sbatch_directive_from_script_body(
        self, mock_ssh_manager, sample_config
    ):
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        cmd = "#!/bin/bash\n#SBATCH --array=1-10%5\necho hi\n"
        script = _render_script(manager, cmd)

        # User directive lands in the prologue, before `cd`.
        array_idx = script.index("#SBATCH --array=1-10%5")
        cd_idx = script.index("cd /scratch/user/proj ||")
        assert array_idx < cd_idx
        # And before the template's hardcoded --output= bookkeeping line, so
        # crewster's run-tracking output path always wins over any user override.
        output_idx = script.index("--output=/scratch/user/proj/.crewster/runs/test_run")
        assert array_idx < output_idx
        # User shebang is stripped (template emits its own).
        assert script.count("#!/bin/bash") == 1
        # Body retains the executable line.
        assert "echo hi" in script

    def test_render_hoists_multiple_pjm_directives(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=12"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        cmd = '#!/bin/bash\n#PJM -L "rscgrp=small"\n#PJM -j\n#PJM -N myjob\necho pjm\n'
        script = _render_script(manager, cmd)

        cd_idx = script.index("cd /scratch/user/proj ||")
        for directive in ('#PJM -L "rscgrp=small"', "#PJM -j", "#PJM -N myjob"):
            assert directive in script
            assert script.index(directive) < cd_idx
        # Original order preserved.
        assert (
            script.index('#PJM -L "rscgrp=small"')
            < script.index("#PJM -j")
            < script.index("#PJM -N myjob")
        )

    def test_user_directive_emitted_after_config_directive_slurm(
        self, mock_ssh_manager, sample_config
    ):
        """User directive wins on conflict via scheduler last-occurrence-wins."""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        cmd = "#!/bin/bash\n#SBATCH --partition=cpu\necho hi\n"
        script = _render_script(manager, cmd)

        config_partition = script.index("#SBATCH --partition=gpu")
        user_partition = script.index("#SBATCH --partition=cpu")
        assert config_partition < user_partition

    def test_user_directive_emitted_after_config_directive_pjm(self, mock_ssh_manager):
        config = HpcConfig(
            cluster=ClusterConfig(
                host="myhpc", workdir="/scratch/user/proj", scheduler="pjm"
            ),
            env=EnvConfig(),
            pjm=PjmConfig(options=[["-L", "node=12"]]),
        )
        manager = JobManager(ssh_manager=mock_ssh_manager, config=config)
        cmd = '#!/bin/bash\n#PJM -L "node=4"\necho pjm\n'
        script = _render_script(manager, cmd)

        config_node = script.index("#PJM -L node=12")
        user_node = script.index('#PJM -L "node=4"')
        assert config_node < user_node

    def test_render_no_user_directives_unchanged(self, mock_ssh_manager, sample_config):
        """Plain command without directives: rendered output matches the
        pre-hoist behavior — user_directives block emits nothing extra."""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        script = _render_script(manager, "python train.py")
        # Sanity: the command body is at the bottom, config directives at top.
        assert "python train.py" in script
        assert script.index("#SBATCH --partition=gpu") < script.index("python train.py")

    def test_legacy_submit_job_hoists_user_directives(
        self, mock_ssh_manager, sample_config
    ):
        """Legacy `submit_job(cmd)` path also hoists user directives so the
        two submission paths render consistent prologues."""
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)

        cmd = "#!/bin/bash\n#SBATCH --array=1-5\necho hi\n"
        script = _submit_job_script(manager, cmd)

        cd_idx = script.index("cd /scratch/user/proj ||")
        assert script.index("#SBATCH --array=1-5") < cd_idx
        assert script.count("#!/bin/bash") == 1


class TestJobScriptDirectory:
    """The rendered job script, run by bash from a directory other than the job's."""

    # A plain name, and one with characters that a shell interprets.
    @pytest.fixture(
        params=["job", "a b'$HOME\"`touch bt.txt`$(touch cs.txt);&"],
        ids=["plain", "shell-chars"],
    )
    def job_dir(self, request: pytest.FixtureRequest, tmp_path: Path) -> Path:
        """The job's directory, not created."""
        return tmp_path / request.param

    @pytest.fixture(params=["submit_run", "submit_job"])
    def run_job_script(
        self,
        request: pytest.FixtureRequest,
        mock_ssh_manager: MagicMock,
        sample_config: HpcConfig,
        tmp_path: Path,
        job_dir: Path,
    ) -> Callable[[], subprocess.CompletedProcess[str]]:
        """Return a function that runs the script one submission path renders
        for a job in ``job_dir``. In that script, setup and the command each
        create a file by relative path, and the command exits 7."""
        cmd = "touch cmd.txt; exit 7"
        sample_config.env = EnvConfig(setup=[{"touch": ["setup.txt"]}])
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        if request.param == "submit_run":
            sample_config.cluster.workdir = str(tmp_path)
            script = _render_script(manager, cmd, cwd_relative=Path(job_dir.name))
        else:
            # submit_job has no cwd_relative, so the workdir is the job's directory.
            # Set as if resolved: resolution rejects some of these characters.
            manager.workdir = str(job_dir)
            script = _submit_job_script(manager, cmd)

        script_path = tmp_path / "job.sh"
        script_path.write_text(script)
        start = tmp_path / "start"
        start.mkdir()
        return lambda: subprocess.run(
            ["bash", str(script_path)],
            cwd=start,
            capture_output=True,
            text=True,
            check=False,
        )

    @pytest.mark.parametrize("submit", [_render_script, _submit_job_script])
    def test_relative_directory_is_entered_through_cd_command(
        self,
        mock_ssh_manager: MagicMock,
        sample_config: HpcConfig,
        submit: Callable[[JobManager], str],
    ) -> None:
        sample_config.cluster.workdir = "proj"
        manager = JobManager(ssh_manager=mock_ssh_manager, config=sample_config)
        assert "\ncd ./proj || exit 1\n" in submit(manager)

    def test_missing_directory_stops_the_job(
        self,
        run_job_script: Callable[[], subprocess.CompletedProcess[str]],
        tmp_path: Path,
        job_dir: Path,
    ) -> None:
        result = run_job_script()

        assert result.returncode == 1
        assert str(job_dir) in result.stderr
        # Neither setup nor the command ran, in the start directory or elsewhere.
        assert list(tmp_path.rglob("*.txt")) == []

    def test_existing_directory_runs_setup_and_command(
        self,
        run_job_script: Callable[[], subprocess.CompletedProcess[str]],
        tmp_path: Path,
        job_dir: Path,
    ) -> None:
        job_dir.mkdir()

        result = run_job_script()

        assert result.returncode == 7
        assert set(tmp_path.rglob("*.txt")) == {
            job_dir / "setup.txt",
            job_dir / "cmd.txt",
        }
