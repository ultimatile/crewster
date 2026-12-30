"""Sync manager tests"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from command_error_fixtures import COMMAND_ERROR_CASES
from rejection_fixtures import make_ssh_failure

from crewster.config import ClusterConfig, EnvConfig, HpcConfig, SlurmConfig, SyncConfig
from crewster.ssh import SSHManager
from crewster.sync import SyncManager, SyncResult


@pytest.fixture
def mock_ssh_manager():
    mock = MagicMock(spec=SSHManager)
    mock.use_control_master = True
    mock._control_path = "/tmp/crewster_abcd1234/ssh"
    return mock


@pytest.fixture
def sample_config():
    return HpcConfig(
        cluster=ClusterConfig(host="myhpc", workdir="/scratch/user/proj"),
        env=EnvConfig(),
        sync=SyncConfig(ignore=[".git", "__pycache__"]),
        slurm=SlurmConfig(
            options={"partition": "gpu", "time": "02:00:00", "mem": "32G"}
        ),
    )


class TestSyncResult:
    def test_sync_result_fields(self):
        result = SyncResult(success=True, dry_run=False)
        assert result.success is True
        assert result.dry_run is False


class TestSyncManagerInit:
    def test_init_with_ssh_and_config(self, mock_ssh_manager, sample_config):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        assert manager.ssh_manager == mock_ssh_manager
        assert manager.config == sample_config


class TestSyncManagerSyncInputs:
    def test_sync_inputs_dry_run(self, mock_ssh_manager, sample_config, temp_dir):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = manager.sync_inputs(local_path=temp_dir, dry_run=True)
            assert result.dry_run is True
            call_args = mock_run.call_args[0][0]
            assert "--dry-run" in call_args

    def test_sync_inputs_apply(self, mock_ssh_manager, sample_config, temp_dir):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = manager.sync_inputs(local_path=temp_dir, dry_run=False)
            assert result.dry_run is False
            call_args = mock_run.call_args[0][0]
            assert "--dry-run" not in call_args

    def test_sync_inputs_uses_rsync(self, mock_ssh_manager, sample_config, temp_dir):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            manager.sync_inputs(local_path=temp_dir, dry_run=True)
            call_args = mock_run.call_args[0][0]
            assert call_args[0] == "rsync"

    def test_sync_inputs_target_path(self, mock_ssh_manager, sample_config, temp_dir):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            manager.sync_inputs(local_path=temp_dir, dry_run=True)
            call_args = mock_run.call_args[0][0]
            args_str = " ".join(call_args)
            assert "myhpc:/scratch/user/proj" in args_str

    def test_sync_inputs_excludes_patterns(
        self, mock_ssh_manager, sample_config, temp_dir
    ):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            manager.sync_inputs(local_path=temp_dir, dry_run=True)
            call_args = mock_run.call_args[0][0]
            assert "--exclude" in call_args


class TestBuildRsyncControlMaster:
    def test_rsync_includes_control_master_when_enabled(
        self, mock_ssh_manager, sample_config, temp_dir
    ):
        mock_ssh_manager.use_control_master = True
        mock_ssh_manager._control_path = "/tmp/crewster_efgh5678/ssh"
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            manager.sync_push(local_path=temp_dir, dry_run=True)
            call_args = mock_run.call_args[0][0]
            e_index = call_args.index("-e")
            ssh_opts = call_args[e_index + 1]
            assert "ControlMaster=auto" in ssh_opts
            assert "ControlPath=/tmp/crewster_efgh5678/ssh" in ssh_opts
            assert "ControlPersist=10m" in ssh_opts

    def test_rsync_excludes_control_master_when_disabled(
        self, mock_ssh_manager, sample_config, temp_dir
    ):
        mock_ssh_manager.use_control_master = False
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            manager.sync_push(local_path=temp_dir, dry_run=True)
            call_args = mock_run.call_args[0][0]
            e_index = call_args.index("-e")
            ssh_opts = call_args[e_index + 1]
            assert "ControlMaster" not in ssh_opts
            assert ssh_opts == "ssh -o LogLevel=ERROR"

    def test_rsync_and_ssh_share_one_connection(
        self, sample_config: HpcConfig, temp_dir: Path
    ) -> None:
        ssh = SSHManager(host="myhpc")
        manager = SyncManager(ssh_manager=ssh, config=sample_config)
        rsync_command = manager._build_rsync_command(temp_dir, dry_run=True)
        ssh_options = rsync_command[rsync_command.index("-e") + 1].split()
        [control_path] = [
            arg
            for arg in ssh._build_ssh_command("true")
            if arg.startswith("ControlPath=")
        ]
        assert control_path in ssh_options

    @pytest.mark.parametrize("enabled", [True, False])
    def test_rsync_creates_control_directory_only_for_connection_sharing(
        self, enabled: bool, sample_config: HpcConfig, temp_dir: Path
    ) -> None:
        ssh = SSHManager(host="myhpc", use_control_master=enabled)
        manager = SyncManager(ssh_manager=ssh, config=sample_config)
        with patch("tempfile.mkdtemp", wraps=tempfile.mkdtemp) as mkdtemp:
            manager._build_rsync_command(temp_dir, dry_run=True)
        assert mkdtemp.called is enabled


class TestRemoteDir:
    def test_ensure_remote_dir(self, mock_ssh_manager, sample_config):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        manager.ensure_remote_dir()
        mock_ssh_manager.run_command.assert_called_once_with(
            "mkdir", ["-p", "/scratch/user/proj"]
        )

    def test_ensure_remote_dir_tilde(self, mock_ssh_manager, sample_config):
        sample_config.cluster.workdir = "~/proj"
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.side_effect = [
            MagicMock(stdout="/home/user\n"),  # printenv HOME
            MagicMock(),  # mkdir
        ]
        manager.ensure_remote_dir()
        mock_ssh_manager.run_command.assert_any_call("printenv", ["HOME"])
        mock_ssh_manager.run_command.assert_any_call("mkdir", ["-p", "/home/user/proj"])

    def test_workdir_is_resolved_once(self, mock_ssh_manager, sample_config):
        sample_config.cluster.workdir = "/scratch/${USER}/proj"
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        mock_ssh_manager.run_command.return_value = MagicMock(stdout="alice\n")

        assert manager.remote_dir_exists() is True
        manager.ensure_remote_dir()

        assert [c.args for c in mock_ssh_manager.run_command.call_args_list] == [
            ("printenv", ["USER"]),
            ("test", ["-d", "/scratch/alice/proj"]),
            ("mkdir", ["-p", "/scratch/alice/proj"]),
        ]

    def test_unresolved_workdir_is_not_a_missing_directory(
        self, mock_ssh_manager, sample_config
    ):
        sample_config.cluster.workdir = "/scratch/$(id)/proj"
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        with pytest.raises(ValueError, match="unsupported characters"):
            manager.remote_dir_exists()

    def test_remote_dir_exists_uses_resolve(self, mock_ssh_manager, sample_config):
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        assert manager.remote_dir_exists() is True
        mock_ssh_manager.run_command.assert_called_once_with(
            "test", ["-d", "/scratch/user/proj"]
        )

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                make_ssh_failure("", cmd="test -d /scratch/user/proj"),
                id="dir-missing",
            ),
            *COMMAND_ERROR_CASES,
        ],
    )
    def test_remote_dir_exists_false_when_check_fails(
        self, mock_ssh_manager, sample_config, error
    ):
        mock_ssh_manager.run_command.side_effect = error
        manager = SyncManager(ssh_manager=mock_ssh_manager, config=sample_config)
        assert manager.remote_dir_exists() is False
