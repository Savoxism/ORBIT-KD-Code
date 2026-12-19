"""Recompute every golden case and compare it with the recorded one.

See ``tests/golden_cases.py``. A mismatch means a number the refactor was meant to
leave alone has moved; re-record (``python tests/golden_cases.py <case>``) only in
a commit whose purpose is to move it.
"""

from __future__ import annotations

import json

import pytest
import torch
from golden_cases import (
    CASES,
    E2E_CASES,
    GOLDEN_PATH,
    SNAPSHOT_PATH,
    run_case,
    snapshots,
)

pytestmark = pytest.mark.golden

UNIT_TOL = {"rtol": 1e-5, "atol": 1e-6}
# A few optimizer steps amplify float reassociation; still far below any real change.
E2E_TOL = {"rtol": 1e-4, "atol": 1e-5}


@pytest.fixture(scope="module")
def golden():
    if not GOLDEN_PATH.exists():
        pytest.skip("no golden file recorded")
    return torch.load(GOLDEN_PATH)


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_matches_golden(name, golden):
    assert name in golden, f"{name} was never recorded"
    expected = golden[name]
    actual = run_case(name)
    assert sorted(actual) == sorted(expected), (
        f"{name}: recorded keys differ\n"
        f"  missing: {sorted(set(expected) - set(actual))}\n"
        f"  new:     {sorted(set(actual) - set(expected))}"
    )
    tol = E2E_TOL if name in E2E_CASES else UNIT_TOL
    for key in sorted(expected):
        want, got = expected[key], actual[key]
        assert got.shape == want.shape, (
            f"{name}/{key}: shape {got.shape} != {want.shape}"
        )
        if want.is_floating_point():
            torch.testing.assert_close(
                got.to(want.dtype), want, **tol, msg=lambda m: f"{name}/{key}: {m}"
            )
        else:
            assert torch.equal(got, want), f"{name}/{key} differs"


def test_config_snapshots():
    if not SNAPSHOT_PATH.exists():
        pytest.skip("no snapshot recorded")
    expected = json.loads(SNAPSHOT_PATH.read_text())
    actual = json.loads(json.dumps(snapshots(), sort_keys=True))
    for section in ("configs",):
        assert sorted(actual[section]) == sorted(expected[section]), section
        for key in expected[section]:
            assert actual[section][key] == expected[section][key], f"{section}/{key}"
