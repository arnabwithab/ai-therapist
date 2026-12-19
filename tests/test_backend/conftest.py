"""Make backend tests independent of ambient crisis-router environment."""

import pytest

_CRISIS_ENV_VARS = (
    "CRISIS_ROUTER",
    "CRISIS_THRESHOLD",
    "CRISIS_SCORER_URL",
    "CRISIS_SCORER_TIMEOUT_S",
    "CRISIS_PROBE_PATH",
    "CRISIS_HIDDEN_DIR",
    "CRISIS_HIDDEN_TTL_S",
    "CRISIS_PROBE_TIMEOUT_S",
)


@pytest.fixture(autouse=True)
def _clear_crisis_env(monkeypatch):
    for name in _CRISIS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
