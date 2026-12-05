"""Shared config fixtures for the config and CLI suites.

A plain helper module (not conftest.py), so the constants stay importable at
collection time for ``parametrize``.
"""

# A [cluster] table with its required fields, for configs testing other keys,
# as TOML and as the dict it parses to.
CLUSTER_TOML = "[cluster]\nhost = 'test'\nworkdir = '/remote/proj'\n"
CLUSTER_FIELDS = {"host": "test", "workdir": "/remote/proj"}

# Pydantic's message for a key the schema does not declare.
EXTRA_KEY_MESSAGE = "Extra inputs are not permitted"
