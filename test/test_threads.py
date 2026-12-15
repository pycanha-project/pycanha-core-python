"""Test bindings for the process-wide thread counts."""

import pycanha_core as pcc
import pytest


@pytest.fixture
def default_threads():
    pcc.set_threads(0)
    yield pcc.solver_threads(), pcc.application_threads()
    pcc.set_threads(0)


def test_defaults(default_threads):
    solver, application = default_threads
    assert pcc.physical_cores() >= 1
    assert solver >= 1
    assert application >= 1


def test_set_both_and_restore(default_threads):
    pcc.set_threads(2)
    assert pcc.solver_threads() == 2
    assert pcc.application_threads() == 2
    pcc.set_threads(0)
    assert (pcc.solver_threads(), pcc.application_threads()) == default_threads


def test_set_one(default_threads):
    pcc.set_solver_threads(1)
    pcc.set_application_threads(3)
    assert pcc.solver_threads() == 1
    assert pcc.application_threads() == 3
    pcc.set_solver_threads(0)
    assert pcc.solver_threads() == default_threads[0]
    assert pcc.application_threads() == 3


def test_a_negative_count_is_refused(default_threads):
    with pytest.raises(ValueError):
        pcc.set_threads(-1)
    with pytest.raises(ValueError):
        pcc.set_solver_threads(-2)
    with pytest.raises(ValueError):
        pcc.set_application_threads(-3)
    assert (pcc.solver_threads(), pcc.application_threads()) == default_threads
