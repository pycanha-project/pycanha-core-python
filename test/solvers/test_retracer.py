"""Retracers written in Python."""

import gc
import sys
import weakref

import numpy as np
import pycanha_core as pcc
import pytest
from scipy.sparse import csr_matrix

solvers = pcc.solvers
Retracer = solvers.Retracer
RetracerCounters = solvers.RetracerCounters

AREA = 1.5
SPACE = 1000


def emissivity(temperature):
    """0.2 at 200 K to 0.9 at 400 K, held outside."""
    return 0.2 + 0.7 * (min(max(temperature, 200.0), 400.0) - 200.0) / 200.0


class PatternRetracer(Retracer):
    """Answers as configured and records the calls."""

    def __init__(self, load=(), overflow=None):
        super().__init__()
        self.calls = []
        self.ready = True
        self.refusals = 0
        self.changes_structure = False
        self.load = load
        self.couplings = csr_matrix((0, 0)) if overflow is None else overflow

    def is_initialized(self):
        return self.ready

    def begin_solve(self):
        self.calls.append("begin_solve")

    def update(self):
        self.calls.append("update")

    def accepts_convergence(self, tolerance):
        self.calls.append("accepts_convergence")
        self.refusals -= 1
        return self.refusals < 0

    def internal_load(self):
        return self.load

    def overflow(self):
        return self.couplings

    def counters(self):
        return RetracerCounters(retraces=3, overflow_couplings=1, overflow_share=0.25)

    def end_solve(self):
        self.calls.append("end_solve")
        return self.changes_structure


class EmissivityRetracer(PatternRetracer):
    """Writes GR(1, space) = A eps(T1) when the temperature of node 1 moved."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.retraces = 0
        self.temperature = None

    def begin_solve(self):
        self.retraces = 0
        self.update()

    def update(self):
        temperature = self.model.nodes.get_T(1)
        if temperature != self.temperature:
            self.model.radiative_couplings.set_coupling_value(
                1, SPACE, AREA * emissivity(temperature)
            )
            self.temperature = temperature
            self.retraces += 1

    def accepts_convergence(self, tolerance):
        return abs(self.model.nodes.get_T(1) - self.temperature) <= tolerance

    def counters(self):
        return RetracerCounters(retraces=self.retraces)


def plate(with_formula=False):
    model = pcc.tmm.ThermalMathematicalModel("plate")
    model.add_nodes(
        np.array([1]), T=np.array([300.0]), C=np.array([500.0]), qi=np.array([200.0])
    )
    model.add_nodes(np.array([SPACE]), type=pcc.NodeType.BOUNDARY, T=np.array([3.0]))
    model.add_radiative_coupling(1, SPACE, AREA * emissivity(300.0))
    if with_formula:
        model.parameters.add_parameter("A", AREA)
        model.parameters.add_table(
            "eps", pcc.tmm.LookupTable1D(np.array([200.0, 400.0]), np.array([0.2, 0.9]))
        )
        model.formulas.add_formula(f"GR(1,{SPACE})", "A * eps(T1)")
    return model


def steady(model, retracer=None):
    solver = solvers.steady.SteadyState(model)
    solver.max_iterations = 100
    solver.tolerance = 1e-9
    solver.set_retracer(retracer)
    solver.initialize()
    return solver


class TestAgainstAFormula:
    """GR = A eps(T) written by a retracer and by a formula."""

    def test_steady_state(self):
        reference = plate(with_formula=True)
        steady(reference).solve()

        model = plate()
        retracer = EmissivityRetracer(model)
        solver = steady(model, retracer)
        solver.solve()
        assert solver.converged
        temperature = model.nodes.get_T(1)
        assert temperature == pytest.approx(reference.nodes.get_T(1), abs=1e-7)
        # Closed form: what is dissipated is radiated.
        radiated = 5.670374419e-8 * AREA * emissivity(temperature) * (temperature**4 - 3.0**4)
        assert radiated == pytest.approx(200.0, rel=1e-8)
        assert retracer.retraces > 1
        assert solver.report().retraces == retracer.retraces

    def test_transient(self):
        def run(model, retracer=None):
            solver = solvers.transient.CrankNicolson(model)
            solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0)
            solver.max_iterations = 100
            solver.tolerance = 1e-9
            solver.set_retracer(retracer)
            solver.initialize()
            solver.solve()
            assert solver.converged
            return solver.output_model.T.values[:, 0].copy(), solver.report()

        expected, _ = run(plate(with_formula=True))
        model = plate()
        retracer = EmissivityRetracer(model)
        temperatures, report = run(model, retracer)
        assert abs(temperatures[-1] - 300.0) > 1.0
        np.testing.assert_allclose(temperatures, expected, atol=1e-6)
        assert report.retraces == retracer.retraces > report.steps


class TestTheInterface:
    def test_the_order_of_the_calls(self, basic_tm):
        retracer = PatternRetracer()
        basic_tm.callbacks.solver_loop = lambda context: retracer.calls.append("callback")
        solver = basic_tm.solvers.steady.steady_state
        solver.max_iterations = 100
        solver.set_retracer(retracer)
        assert solver.retracer is retracer
        solver.initialize()
        solver.solve()
        calls = retracer.calls
        assert calls[0] == "begin_solve"
        assert calls[-1] == "end_solve"
        assert calls.count("callback") == calls.count("update") > 0
        for position, call in enumerate(calls):
            if call == "callback":
                assert calls[position - 1] == "update"

    def test_the_counters_reach_the_report(self, basic_tmm):
        solver = steady(basic_tmm, PatternRetracer())
        solver.solve()
        report = solver.report()
        assert report.retraces == 3
        assert report.overflow_couplings == 1
        assert report.overflow_share == 0.25
        assert report.to_dict()["retraces"] == 3

    def test_it_can_refuse_convergence(self, basic_tmm_factory):
        plain = steady(basic_tmm_factory())
        plain.solve()
        retracer = PatternRetracer()
        retracer.refusals = 2
        solver = steady(basic_tmm_factory(), retracer)
        solver.solve()
        assert solver.converged
        assert solver.report().iterations == plain.report().iterations + 2

    @pytest.mark.parametrize("form", [np.asarray, list, tuple], ids=["array", "list", "tuple"])
    def test_the_internal_load_is_added_to_the_node_loads(self, basic_tmm_factory, form):
        watts = 40.0
        reference = basic_tmm_factory()
        reference.nodes.set_qr(20, watts)
        steady(reference).solve()

        model = basic_tmm_factory()
        load = [0.0] * model.nodes.num_nodes
        load[model.nodes.get_idx_from_node_num(20)] = watts
        solver = steady(model, PatternRetracer(load=form(load)))
        solver.solve()
        for node in (10, 15, 20, 25):
            assert model.nodes.get_T(node) == pytest.approx(reference.nodes.get_T(node), abs=1e-7)

    def test_the_overflow_is_part_of_the_output(self, basic_tmm):
        nodes = basic_tmm.nodes
        low, high = sorted(nodes.get_idx_from_node_num(n) for n in (10, 20))
        size = nodes.num_nodes
        overflow = csr_matrix(([0.3], ([low], [high])), shape=(size, size))
        solver = solvers.transient.CrankNicolson(basic_tmm)
        solver.set_simulation_time(0.0, 1.0, 0.5, 0.5)
        solver.output_attributes = {pcc.DataModelAttribute.KR}
        solver.set_retracer(PatternRetracer(overflow=overflow))
        solver.initialize()
        solver.solve()
        couplings = solver.output_model.radiative_couplings.at(0).toarray()
        assert couplings[low, high] == couplings[high, low] == pytest.approx(0.3)

    def test_the_solver_waits_for_its_retracer(self, basic_tmm):
        retracer = PatternRetracer()
        solver = steady(basic_tmm, retracer)
        assert solver.is_initialized()
        retracer.ready = False
        assert not solver.is_initialized()
        solver.set_retracer(None)
        assert solver.retracer is None
        assert solver.is_initialized()

    def test_a_change_of_the_structure_deinitializes_the_solver(self, basic_tmm):
        retracer = PatternRetracer()
        retracer.changes_structure = True
        solver = steady(basic_tmm, retracer)
        solver.solve()
        assert not solver.is_initialized()

    def test_where_it_is_refused(self, basic_tmm, basic_tm):
        with pytest.raises(ValueError):
            basic_tm.solvers.sensitivity.jacobian_propagation.set_retracer(PatternRetracer())
        solver = solvers.steady.SteadyState(basic_tmm)
        solver.fixed_couplings = True
        solver.set_retracer(PatternRetracer())
        with pytest.raises(ValueError, match="fixed_couplings"):
            solver.initialize()


class TestMistakes:
    @pytest.mark.parametrize(
        "name", ["begin_solve", "update", "accepts_convergence", "counters", "end_solve"]
    )
    def test_an_exception_reaches_the_caller_of_solve(self, basic_tmm, name):
        def broken(self, *_):
            raise KeyError(name)

        retracer = type("Broken", (PatternRetracer,), {name: broken})()
        solver = steady(basic_tmm, retracer)
        with pytest.raises(KeyError, match=name):
            solver.solve()

    def test_an_exception_in_is_initialized_counts_as_false(self, basic_tmm, monkeypatch):
        class Broken(PatternRetracer):
            def is_initialized(self):
                raise KeyError("on purpose")

        seen = []
        solver = steady(basic_tmm, Broken())
        monkeypatch.setattr(sys, "unraisablehook", lambda info: seen.append(info.exc_type))
        assert solver.is_initialized() is False
        assert seen == [KeyError]

    @pytest.mark.parametrize(
        "name",
        [
            "begin_solve",
            "update",
            "accepts_convergence",
            "internal_load",
            "overflow",
            "counters",
            "end_solve",
        ],
    )
    def test_a_missing_function_is_named(self, basic_tmm, name):
        functions = {
            key: value
            for key, value in vars(PatternRetracer).items()
            if callable(value) and key not in (name, "__init__")
        }

        def __init__(self):
            Retracer.__init__(self)
            self.calls = []
            self.ready = True
            self.refusals = 0
            self.changes_structure = False
            self.load = ()
            self.couplings = csr_matrix((0, 0))

        incomplete = type("Incomplete", (Retracer,), {**functions, "__init__": __init__})
        solver = solvers.transient.CrankNicolson(basic_tmm)
        solver.set_simulation_time(0.0, 1.0, 0.5, 0.5)
        solver.output_attributes = {pcc.DataModelAttribute.T, pcc.DataModelAttribute.KR}
        solver.set_retracer(incomplete())
        solver.initialize()
        with pytest.raises((RuntimeError, TypeError), match=rf"Incomplete.*{name}"):
            solver.solve()

    def test_a_missing_is_initialized_counts_as_false(self, basic_tmm, monkeypatch):
        class Incomplete(Retracer):
            pass

        seen = []
        monkeypatch.setattr(sys, "unraisablehook", lambda info: seen.append(str(info.exc_value)))
        solver = steady(basic_tmm, Incomplete())
        assert solver.is_initialized() is False
        assert "is_initialized" in seen[0]

    def test_a_forgotten_super_init_is_named(self, basic_tmm):
        class Forgetful(PatternRetracer):
            def __init__(self):
                self.calls = []

        solver = solvers.steady.SteadyState(basic_tmm)
        with pytest.raises(TypeError, match="Forgetful"):
            solver.set_retracer(Forgetful())

    def test_something_else_is_refused(self, basic_tmm):
        with pytest.raises((TypeError, RuntimeError)):
            solvers.steady.SteadyState(basic_tmm).set_retracer(object())

    @pytest.mark.parametrize("length", [1, 4, 6])
    @pytest.mark.parametrize("form", [np.zeros, lambda n: [0.0] * n], ids=["array", "list"])
    def test_a_load_of_another_length_is_refused(self, basic_tmm, length, form):
        solver = steady(basic_tmm, PatternRetracer(load=form(length)))
        with pytest.raises(ValueError, match=rf"PatternRetracer.*{length} values.*\(5\)"):
            solver.solve()
        # An empty one means no load.
        solver.set_retracer(PatternRetracer(load=form(0)))
        solver.solve()

    def test_an_overflow_of_another_size_is_refused(self, basic_tmm):
        solver = solvers.transient.CrankNicolson(basic_tmm)
        solver.set_simulation_time(0.0, 1.0, 0.5, 0.5)
        solver.output_attributes = {pcc.DataModelAttribute.KR}
        solver.set_retracer(PatternRetracer(overflow=csr_matrix((3, 3))))
        solver.initialize()
        with pytest.raises(ValueError, match="3 x 3"):
            solver.solve()


class TestLifetime:
    def test_the_solver_keeps_it_alive(self, basic_tmm):
        solver = steady(basic_tmm, PatternRetracer())
        gc.collect()
        assert type(solver.retracer) is PatternRetracer
        solver.solve()
        assert solver.report().retraces == 3

    def test_it_is_freed_with_its_solver(self):
        model = plate()
        retracer = EmissivityRetracer(model)
        solver = steady(model, retracer)
        solver.solve()
        probe = weakref.ref(retracer)
        del model, retracer, solver
        gc.collect()
        assert probe() is None

    def test_detaching_frees_it(self, basic_tmm):
        solver = steady(basic_tmm, PatternRetracer())
        probe = weakref.ref(solver.retracer)
        solver.set_retracer(None)
        gc.collect()
        assert probe() is None
