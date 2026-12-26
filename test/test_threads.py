"""The two process-wide thread counts."""

import pycanha_core as pcc
import pytest


@pytest.fixture(autouse=True)
def _restore():
    yield
    pcc.set_threads(0)


def test_defaults():
    assert 1 <= pcc.physical_cores() <= pcc.application_threads()
    assert pcc.solver_threads() >= 1


def test_each_count_is_set_on_its_own():
    default = pcc.application_threads()
    pcc.set_solver_threads(3)
    assert (pcc.solver_threads(), pcc.application_threads()) == (3, default)
    pcc.set_application_threads(2)
    assert (pcc.solver_threads(), pcc.application_threads()) == (3, 2)
    pcc.set_threads(5)
    assert (pcc.solver_threads(), pcc.application_threads()) == (5, 5)
    pcc.set_threads(0)
    assert pcc.application_threads() == default


@pytest.mark.parametrize(
    "setter", [pcc.set_threads, pcc.set_solver_threads, pcc.set_application_threads]
)
def test_a_negative_count_is_refused(setter):
    with pytest.raises(ValueError):
        setter(-1)
