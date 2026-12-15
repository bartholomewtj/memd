"""The research registry must stay internally consistent: schema, enums and cross-references."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "research" / "tools" / "registry.py"

# research/ is private and absent from the public mirror, where this test has nothing to check.
pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="research registry not present in this checkout")


def _tool():
    spec = importlib.util.spec_from_file_location("research_registry", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_is_consistent():
    tool = _tool()
    assert tool.check(tool.load()) == []


def test_every_release_keeps_the_whole_scorecard():
    """From 0.2.5 on, each release records quality, the locked total, latency and tokens on held-out."""
    tool = _tool()
    rows = {system["id"]: picks for system, picks in tool.lineage(tool.load())}
    for version in ("memd-0.2.5", "memd-0.2.6", "memd-0.2.7", "memd-0.2.8", "memd-0.2.9"):
        assert {"quality", "composite_total", "eff_ms", "mean_tokens"} <= set(rows[version]), version
