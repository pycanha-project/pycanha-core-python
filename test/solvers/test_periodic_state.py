"""PeriodicState: the periodic state of a model whose loads repeat (an orbit)."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

solvers = pcc.solvers
transient = solvers.transient
tmm = pcc.tmm

PERIOD = 6000.0
STEP = 60.0
SIDE = 4
JOINT = 500
CHAIN = [501, 502, 503]
SPACE = 9999


def build_orbit_model(model):
    """A 4 x 4 plate in the sun for 55 % of each period, radiating to space, and a
    slow dissipating chain joined to its centre through a node without capacity."""
    plate = np.arange(1, SIDE * SIDE + 1, dtype=np.int32)
    model.add_nodes(plate, T=np.full(plate.size, 250.0), C=np.full(plate.size, 2000.0))
    model.add_nodes(np.array([JOINT], dtype=np.int32), T=np.array([250.0]), C=np.array([0.0]))
    chain = np.array(CHAIN, dtype=np.int32)
    model.add_nodes(chain, T=np.full(3, 250.0), C=np.full(3, 4000.0), qi=np.full(3, 2.0))
    model.add_nodes(
        np.array([SPACE], dtype=np.int32), type=tmm.NodeType.BOUNDARY, T=np.array([3.0])
    )
    links = []
    for node in plate.tolist():
        if node % SIDE != 0:
            links.append((node, node + 1, 0.5))
        if node + SIDE <= SIDE * SIDE:
            links.append((node, node + SIDE, 0.5))
    centre = (SIDE // 2) * SIDE + SIDE // 2 + 1
    links += [(JOINT, centre, 0.2), (JOINT, CHAIN[0], 0.2)]
    links += [(CHAIN[0], CHAIN[1], 0.05), (CHAIN[1], CHAIN[2], 0.05)]
    first, second, value = zip(*links, strict=True)
    model.add_conductive_couplings(
        np.array(first, dtype=np.int32), np.array(second, dtype=np.int32), np.array(value)
    )
    radiating = np.concatenate([plate, chain])
    model.add_radiative_couplings(
        radiating,
        np.full(radiating.size, SPACE, dtype=np.int32),
        np.concatenate([np.full(plate.size, 0.05), np.full(3, 0.005)]),
    )
    model.parameters.add_table(
        "sun",
        tmm.LookupTable1D(
            np.array([0.0, 0.05, 0.55, 0.6, 1.0]) * PERIOD,
            np.array([0.0, 20.0, 20.0, 0.0, 0.0]),
            tmm.InterpolationMethod.LINEAR,
            tmm.ExtrapolationMethod.PERIODIC,
        ),
    )
    for node in plate.tolist():
        model.formulas.add_formula(f"QS{node}", f"{1.0 + 0.1 * node} * sun(time)")
    return model


def configure(solver, **periodic):
    solver.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=50, threads=1))
    solver.set_simulation_time(0.0, PERIOD, STEP, STEP)
    options = transient.PeriodicSettings()
    for name, value in periodic.items():
        setattr(options, name, value)
    solver.periodic = options


def diffusive(model):
    """The diffusive temperatures in the model's node order."""
    nodes = model.nodes
    numbers = [nodes.get_node_num_from_idx(i) for i in range(nodes.num_diff_nodes)]
    return np.array([nodes.get_T(n) for n in numbers])


@pytest.fixture(scope="module")
def reference():
    """320 plain periods, each from the end of the last (slowest multiplier ~0.94)."""
    model = build_orbit_model(tmm.ThermalMathematicalModel("reference"))
    plain = transient.CrankNicolson(model)
    plain.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=50, threads=1))
    plain.set_simulation_time(0.0, PERIOD, STEP, STEP)
    plain.initialize()
    for _ in range(320):
        plain.solve()
    return diffusive(model)


def test_names_and_defaults():
    assert issubclass(transient.PeriodicState, transient.CrankNicolson)
    options = transient.PeriodicSettings()
    assert options.method == transient.PeriodicMethod.NEWTON_PICARD
    assert options.max_periods == 50
    assert options.tolerance == pytest.approx(1e-3)
    assert options == transient.PeriodicSettings()
    assert "NEWTON_PICARD" in repr(options)
    assert {m.name for m in transient.PeriodicMethod} == {
        "PICARD",
        "ANDERSON",
        "NEWTON_PICARD",
        "NEWTON_PICARD_ANDERSON",
    }


def test_registry_holds_one_periodic_state():
    tm = tmm.ThermalModel("registry")
    build_orbit_model(tm.tmm)
    solver = tm.solvers.transient.periodic_state
    assert solver is tm.solvers.transient.periodic_state
    assert isinstance(solver, transient.PeriodicState)
    assert solver.periodic_report.status == solvers.SolveStatus.NOT_RUN


def test_options_out_of_range_raise():
    solver = transient.PeriodicState(build_orbit_model(tmm.ThermalMathematicalModel("o")))
    options = transient.PeriodicSettings()
    options.max_periods = 0
    with pytest.raises(ValueError):
        solver.periodic = options
    assert solver.periodic == transient.PeriodicSettings()


@pytest.mark.parametrize(
    "method",
    [
        transient.PeriodicMethod.NEWTON_PICARD,
        transient.PeriodicMethod.NEWTON_PICARD_ANDERSON,
        transient.PeriodicMethod.ANDERSON,
    ],
)
def test_reaches_the_state_of_plain_repetition(reference, method):
    model = build_orbit_model(tmm.ThermalMathematicalModel("orbit"))
    solver = transient.PeriodicState(model)
    configure(solver, method=method, tolerance=1e-6, max_periods=60)
    solver.initialize()
    solver.solve()
    report = solver.periodic_report
    assert report.converged, str(report)
    assert solver.converged
    assert report.periods <= 25
    assert len(report.changes) == report.periods
    assert np.abs(diffusive(model) - reference).max() < 1e-5
    stored = solver.output_model.get_dense_attribute(pcc.DataModelAttribute.T).values
    assert np.abs(stored[-1, : len(reference)] - stored[0, : len(reference)]).max() <= 1e-6
    values = report.to_dict()
    assert values["periods"] == report.periods
    assert values["status"] == "CONVERGED"
    assert "PeriodicState" in str(report)


def test_free_thermostat_is_not_converged():
    tm = tmm.ThermalModel("thermostat")
    build_orbit_model(tm.tmm)
    state = {"on": False}

    def thermostat(context):
        temperature = context.tmm.nodes.get_T(CHAIN[-1])
        if temperature < 296.0:
            state["on"] = True
        elif temperature > 298.0:
            state["on"] = False
        context.tmm.nodes.set_qi(CHAIN[-1], 5.0 if state["on"] else 2.0)

    tm.callbacks.after_timestep = thermostat
    solver = tm.solvers.transient.periodic_state
    configure(solver, max_periods=20)
    solver.initialize()
    solver.solve()
    report = solver.periodic_report
    assert report.status == solvers.SolveStatus.NOT_CONVERGED
    assert not solver.converged
    assert report.periods == 20
    assert not any(
        c <= 1e-3 and not (p > 1e-3) and lc <= 1e-3
        for c, p, lc in zip(report.changes, report.predicted_errors, report.load_changes)
    )
    assert not math.isnan(report.change)


def test_settling_on_coarse_periods_and_scaled_capacities(reference):
    model = build_orbit_model(tmm.ThermalMathematicalModel("settling"))
    solver = transient.PeriodicState(model)
    configure(solver, tolerance=1e-6, max_periods=60, settling_time_step=300.0, mass_scaling=10.0)
    assert "settling_time_step=300" in repr(solver.periodic)
    solver.initialize()
    solver.solve()
    report = solver.periodic_report
    assert report.converged, str(report)
    assert report.settling_periods >= 1
    assert report.scaled_nodes > 0
    assert report.slow_multipliers
    assert report.equivalent_periods < report.periods
    assert report.to_dict()["settling_periods"] == report.settling_periods
    assert np.abs(diffusive(model) - reference).max() < 1e-5
    capacities = [model.nodes.get_node_from_node_num(n).capacity for n in CHAIN]
    assert capacities == [4000.0, 4000.0, 4000.0]


def test_settling_options_out_of_range_raise():
    solver = transient.PeriodicState(build_orbit_model(tmm.ThermalMathematicalModel("s")))
    options = transient.PeriodicSettings()
    options.mass_scaling = 0.5
    with pytest.raises(ValueError):
        solver.periodic = options
