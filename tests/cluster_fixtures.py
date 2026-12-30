"""Location of the stand-in cluster shared by the CLI and job suites."""

from pathlib import Path

# Executables that stand in for ssh, rsync and sbatch.
FAKE_CLUSTER = Path(__file__).parent / "fake_cluster"
