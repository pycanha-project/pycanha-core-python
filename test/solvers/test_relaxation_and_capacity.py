"""The settings relaxation, relaxation_mode and capacity_scheme."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

solvers = pcc.solvers
CapacityScheme = solvers.CapacityScheme
RelaxationMode = solvers.RelaxationMode
STEFAN_BOLTZMANN = 5.670374419e-8


def bisect(function, low, high):
    """The root of an increasing function."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if function(middle) < 0.0 else (low, middle)
    return 0.5 * (low + high)


def emissivity(temperature):
    """0.15 at 250 K to 0.75 at 350 K, held outside."""
    return 0.15 + 0.6 * (min(max(temperature, 250.0), 350.0) - 250.0) / 100.0


def coated_node(dissipation=115.0):
    """1 m^2 of a coating whose emissivity rises steeply, radiating to 3 K."""
    model = pcc.tmm.ThermalMathematicalModel("coated")
    model.add_nodes(np.array([1]), T=np.array([300.0]), qi=np.array([dissipation]))
    model.add_nodes(np.array([2]), type=pcc.NodeType.BOUNDARY, T=np.array([3.0]))
    model.parameters.add_table(
        "eps_coating", pcc.tmm.LookupTable1D(np.array([250.0, 350.0]), np.array([0.15, 0.75]))
    )
    model.add_radiative_coupling(1, 2, 0.15)
    model.formulas.add_formula("GR(1,2)", "eps_coating(T1)")
    return model


def solve_steady(model, **settings):
    solver = solvers.steady.SteadyState(model)
    solver.set_settings(solvers.Settings(max_iterations=100, tolerance=1e-8, **settings))
    solver.initialize()
    solver.solve()
    return solver.report()


def test_a_steep_coupling_needs_relaxation():
    root = bisect(
        lambda t: STEFAN_BOLTZMANN * emissivity(t) * (t**4 - 3.0**4) - 115.0, 100.0, 500.0
    )
    plain = solve_steady(coated_node(), relaxation_mode=RelaxationMode.FIXED)
    assert not plain.converged
    assert plain.min_relaxation == 1.0

    model = coated_node()
    fixed = solve_steady(model, relaxation=0.5, relaxation_mode=RelaxationMode.FIXED)
    assert fixed.converged
    assert fixed.min_relaxation == fixed.last_relaxation == 0.5
    assert model.nodes.get_T(1) == pytest.approx(root, abs=1e-6)

    # The default is the adaptive mode.
    model = coated_node()
    adaptive = solve_steady(model)
    assert adaptive.converged
    assert adaptive.min_relaxation < 1.0
    assert model.nodes.get_T(1) == pytest.approx(root, abs=1e-6)


@pytest.mark.parametrize("factor", [0.0, -0.1, 1.1, math.nan])
def test_factors_outside_the_range_are_refused(factor):
    with pytest.raises(ValueError):
        solvers.Settings().set("relaxation", factor)


def test_the_settings_by_name():
    settings = solvers.Settings(
        relaxation=0.3,
        relaxation_mode=RelaxationMode.ADAPTIVE,
        capacity_scheme=CapacityScheme.AVERAGE_CAPACITY,
    )
    assert settings.to_dict() == {
        "relaxation": 0.3,
        "relaxation_mode": "ADAPTIVE",
        "capacity_scheme": "AVERAGE_CAPACITY",
    }
    assert solvers.Settings.from_dict(settings.to_dict()) == settings
    settings.set("capacity_scheme", CapacityScheme.AVERAGE_RATE)
    assert settings.capacity_scheme == CapacityScheme.AVERAGE_RATE
    assert str(RelaxationMode.FIXED) == "FIXED"

    context = solvers.ResolveContext()
    context.solver_type = solvers.SolverType.CRANK_NICOLSON
    resolved = solvers.resolve(solvers.Settings(time_step=1.0), context)
    assert resolved.relaxation == 1.0
    assert resolved.relaxation_mode == RelaxationMode.ADAPTIVE
    assert resolved.capacity_scheme == CapacityScheme.AVERAGE_RATE


def closed_pair():
    """Two nodes that only see each other, with capacities linear in T."""
    model = pcc.tmm.ThermalMathematicalModel("closed")
    model.add_nodes(np.array([1, 2]), T=np.array([350.0, 150.0]), C=np.array([53.75, 38.75]))
    model.add_nodes(np.array([3]), type=pcc.NodeType.BOUNDARY, T=np.array([300.0]))
    model.add_conductive_coupling(1, 2, 0.5)
    for node in (1, 2):
        model.formulas.add_formula(f"C{node}", f"27.5 + 0.075 * T{node}")
    return model


@pytest.mark.parametrize("scheme", [CapacityScheme.AVERAGE_CAPACITY, CapacityScheme.AVERAGE_RATE])
def test_the_average_capacity_conserves_energy(scheme):
    def enthalpy(model):
        return sum(27.5 * t + 0.0375 * t**2 for t in (model.nodes.get_T(1), model.nodes.get_T(2)))

    model = closed_pair()
    before = enthalpy(model)
    solver = solvers.transient.CrankNicolson(model)
    solver.capacity_scheme = scheme
    solver.tolerance = 1e-12
    solver.max_iterations = 100
    solver.set_simulation_time(0.0, 100.0, 5.0, 100.0)
    solver.initialize()
    solver.solve()
    error = abs(enthalpy(model) - before)
    if scheme == CapacityScheme.AVERAGE_CAPACITY:
        assert error < 1e-8 * before
    else:
        assert 1e-8 * before < error < 1e-2 * before
