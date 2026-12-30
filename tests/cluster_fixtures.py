"""Locations of the stand-in executables of the CLI and job suites."""

from pathlib import Path

# Executables that stand in for ssh, rsync and sbatch.
FAKE_CLUSTER = Path(__file__).parent / "fake_cluster"

# A cat that fails, for use together with FAKE_CLUSTER.
FAILING_CAT = Path(__file__).parent / "failing_cat"
