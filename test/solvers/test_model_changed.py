"""Solvers refuse a model whose structure changed since initialize()."""

import numpy as np
import pycanha_core as pcc
import pytest

from .models import make_jacobian_tmm

solvers = pcc.solvers
ModelChangedError = solvers.ModelChangedError


def transient(model):
    solver = solvers.transient.CrankNicolson(model)
    solver.set_simulation_time(0.0, 2.0, 0.1, 0.5)
    return solver


def test_is_a_runtime_error():
    assert issubclass(ModelChangedError, RuntimeError)
    assert ModelChangedError.__doc__


@pytest.mark.parametrize("make_solver", [solvers.steady.SteadyState, transient])
def test_a_coupling_added_after_initialize_raises(make_solver, basic_tmm):
    solver = make_solver(basic_tmm)
    solver.initialize()
    basic_tmm.add_conductive_coupling(10, 20, 0.1)
    with pytest.raises(ModelChangedError, match="initialize"):
        solver.solve()


def test_a_node_added_after_initialize_raises(basic_tmm):
    solver = solvers.steady.SteadyState(basic_tmm)
    solver.initialize()
    basic_tmm.add_node(pcc.tmm.Node(30))
    with pytest.raises(ModelChangedError):
        solver.solve()


def test_a_new_value_does_not_raise(basic_tmm):
    solver = transient(basic_tmm)
    solver.initialize()
    basic_tmm.conductive_couplings.set_coupling_value(10, 15, 0.2)
    basic_tmm.nodes.set_qi(15, 100.0)
    solver.solve()
    assert solver.converged


def test_initialize_again_recovers(basic_tmm):
    solver = solvers.steady.SteadyState(basic_tmm)
    solver.max_iterations = 100
    solver.initialize()
    basic_tmm.add_conductive_coupling(10, 20, 0.1)
    with pytest.raises(ModelChangedError):
        solver.solve()
    solver.initialize()
    solver.solve()
    assert solver.converged


def test_a_coupling_added_in_the_solver_loop_callback_raises(basic_tm):
    def solver_loop(context):
        context.tmm.add_conductive_coupling(10, 20, 0.1)

    basic_tm.callbacks.solver_loop = solver_loop
    solver = basic_tm.solvers.steady.steady_state
    solver.initialize()
    with pytest.raises(ModelChangedError, match="callback"):
        solver.solve()


def test_a_coupling_added_in_the_after_timestep_callback_raises(basic_tm):
    def after_timestep(context):
        if context.time > 0.5:
            context.tmm.add_conductive_coupling(10, 20, 0.1)

    basic_tm.callbacks.after_timestep = after_timestep
    solver = basic_tm.solvers.transient.crank_nicolson
    solver.set_simulation_time(0.0, 2.0, 0.1, 0.5)
    solver.initialize()
    with pytest.raises(ModelChangedError, match="callback"):
        solver.solve()
    assert solver.report().status == solvers.SolveStatus.FAILED


class TestFormulasAfterInitialize:
    @pytest.fixture
    def model(self, basic_tmm):
        basic_tmm.parameters.add_parameter("power", 5.0)
        basic_tmm.formulas.add_formula("QI10", "power")
        basic_tmm.formulas.add_formula("QI20", "QI10 + 1")
        return basic_tmm

    @pytest.fixture
    def solver(self, model):
        solver = solvers.steady.SteadyState(model)
        solver.max_iterations = 100
        solver.initialize()
        return solver

    def test_an_added_or_removed_formula_needs_no_initialize(self, model, solver):
        model.formulas.add_formula("QI25", "2 * power")
        assert solver.is_initialized()
        solver.solve()
        assert model.nodes.get_qi(25) == 10.0
        model.formulas.remove_formula("QI25")
        model.nodes.set_qi(25, 1.0)
        solver.solve()
        assert model.nodes.get_qi(25) == 1.0

    @pytest.mark.parametrize("change", ["formula moved", "parameter added", "table added"])
    def test_other_changes_do(self, model, solver, change):
        if change == "formula moved":
            assert model.formulas.move_formula_to_end("QI10")
        elif change == "parameter added":
            model.parameters.add_parameter("other", 1.0)
        else:
            model.parameters.add_table("k", pcc.tmm.LookupTable1D(np.array([0.0, 1.0]), np.array([1.0, 2.0])))
        assert not solver.is_initialized()
        with pytest.raises(ModelChangedError, match="initialize"):
            solver.solve()
        solver.initialize()
        solver.solve()
        assert model.nodes.get_qi(10) == 5.0

    def test_a_callback_may_add_a_formula(self, basic_tm):
        tmm = basic_tm.tmm
        added = []

        def solver_loop(context):
            if not added:
                added.append(True)
                context.tmm.formulas.add_formula("QI25", 15.0)

        basic_tm.callbacks.solver_loop = solver_loop
        solver = basic_tm.solvers.steady.steady_state
        solver.max_iterations = 100
        solver.initialize()
        solver.solve()
        assert tmm.nodes.get_qi(25) == 15.0


def test_the_jacobian_solver_refuses_any_change_of_the_formulas():
    model = make_jacobian_tmm()
    solver = solvers.sensitivity.JacobianPropagation(model)
    solver.set_simulation_time(0.0, 1.0, 0.1, 0.5)
    solver.initialize()
    model.formulas.add_formula("QI1", 2.0)
    assert not solver.is_initialized()
    with pytest.raises(ModelChangedError):
        solver.solve()
    solver.initialize()
    solver.solve()
    assert solver.converged
