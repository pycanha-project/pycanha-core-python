"""Test bindings for one-way (advective) couplings and their use by the solvers."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

solvers = pcc.solvers
tmm = pcc.tmm
EntityType = pcc.parameters.EntityType

INLET = 100
WALL = 200
T_INLET = 350.0
T_WALL = 280.0
FLOW = 2.0  # mass flow x specific heat [W/K]
FILM = 0.5  # conductance to the wall [W/K]


def make_chain(n=3):
    """Nodes 1..n fed by a flow from the inlet boundary node, each coupled to the wall."""
    model = tmm.ThermalMathematicalModel("chain")
    numbers = np.arange(1, n + 1, dtype=np.int32)
    model.add_nodes(numbers, T=np.full(n, T_WALL), C=np.full(n, 1.0))
    model.add_nodes(
        np.array([INLET, WALL], dtype=np.int32),
        type=tmm.NodeType.BOUNDARY,
        T=np.array([T_INLET, T_WALL]),
    )
    model.add_conductive_couplings(numbers, np.full(n, WALL, dtype=np.int32), np.full(n, FILM))
    upstream = np.array([INLET, *range(1, n)], dtype=np.int32)
    model.add_one_way_couplings(upstream, numbers, np.full(n, FLOW))
    return model


def chain_temperature(k):
    """Each node keeps the fraction G / (G + h) of the excess temperature upstream."""
    ratio = FLOW / (FLOW + FILM)
    return T_WALL + ratio**k * (T_INLET - T_WALL)


class TestOneWayCouplings:
    def test_the_direction_is_kept(self):
        model = make_chain(2)
        one_way = model.one_way_couplings
        assert one_way.get_coupling_value(INLET, 1) == FLOW
        assert one_way.get_coupling_value(1, 2) == FLOW
        assert one_way.get_coupling_value(2, 1) == 0.0
        assert one_way.coupling_exists(1, 2)
        assert not one_way.coupling_exists(2, 1)
        assert math.isnan(one_way.get_coupling_value(1, 999))

        model.add_one_way_coupling(2, 1, 0.25)
        assert one_way.get_coupling_value(2, 1) == 0.25
        assert one_way.get_coupling_value(1, 2) == FLOW
        assert one_way.num_couplings == 3
        # It is not a conductive coupling.
        assert model.conductive_couplings.get_coupling_value(1, 2) == 0.0
        assert model.network.one_way_couplings.get_coupling_value(2, 1) == 0.25

    def test_bulk_insertion_from_int64_sums_parallel_flows(self):
        model = make_chain(2)
        report = model.add_one_way_couplings(
            np.array([2, 2], dtype=np.int64),
            np.array([1, 1], dtype=np.int64),
            np.array([0.5, 0.25]),
            tmm.CouplingMerge.SUM,
        )
        assert report.accepted == 2
        assert report.merged == 1
        assert model.one_way_couplings.get_coupling_value(2, 1) == pytest.approx(0.75)

        upstream, downstream, values = model.one_way_couplings.to_arrays()
        stored = sorted(zip(upstream.tolist(), downstream.tolist(), values.tolist()))
        assert stored == sorted([(INLET, 1, FLOW), (1, 2, FLOW), (2, 1, 0.75)])

    def test_a_number_outside_int32_rejects_the_call(self):
        model = make_chain(2)
        report = model.one_way_couplings.add_couplings(
            np.array([2, 2**40], dtype=np.int64),
            np.array([1, 1], dtype=np.int64),
            np.array([0.5, 0.5]),
        )
        assert report.rejected == 2
        assert not model.one_way_couplings.coupling_exists(2, 1)

    def test_structure_versions(self):
        model = make_chain(2)
        before = model.structure_versions()
        model.one_way_couplings.set_coupling_value(1, 2, 3.0)
        assert model.structure_versions() == before
        model.add_one_way_coupling(2, 1, 1.0)
        after = model.structure_versions()
        assert after.one_way > before.one_way
        assert after.conductive == before.conductive

    def test_the_gf_entity_keeps_its_order(self):
        model = make_chain(2)
        model.add_one_way_coupling(2, 1, 0.25)
        entity = model.entity("GF(2,1)")
        assert entity.type == EntityType.GF
        assert (entity.node_1, entity.node_2) == (2, 1)
        assert entity.get_value() == 0.25
        assert model.entities.one_way_coupling(1, 2).get_value() == FLOW
        assert pcc.parameters.Entity.gf(model.network, 1, 2).node_1 == 1

    def test_heat_is_advected_not_conducted(self):
        model = make_chain(2)
        model.nodes.set_T(1, 300.0)
        model.nodes.set_T(2, 290.0)
        assert model.flow_one_way(1, 2) == pytest.approx(FLOW * 10.0)
        assert model.flow_one_way(2, 1) == 0.0
        assert model.flow_conductive(1, 2) == 0.0


class TestSolvers:
    def test_steady_state_follows_the_closed_form(self):
        model = make_chain(3)
        solver = solvers.steady.SteadyState(model)
        solver.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=50))
        solver.initialize()
        assert solver.uses_cholesky is False
        solver.solve()
        assert solver.converged
        for k in (1, 2, 3):
            assert model.nodes.get_T(k) == pytest.approx(chain_temperature(k), abs=1e-8)

    def test_cholesky_is_refused(self):
        model = make_chain(2)
        solver = solvers.steady.SteadyState(model)
        solver.set_settings(solvers.Settings(factorization=solvers.Factorization.CHOLESKY))
        with pytest.raises(ValueError, match="one-way"):
            solver.initialize()
        context = solvers.resolve_context(solvers.SolverType.STEADY_STATE, model)
        assert context.has_one_way is True

    def test_transient_ends_at_the_steady_state(self):
        model = make_chain(3)
        solver = solvers.transient.CrankNicolson(model)
        solver.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=50))
        solver.set_simulation_time(0.0, 200.0, 1.0, 200.0)
        solver.initialize()
        solver.solve()
        assert solver.converged
        for k in (1, 2, 3):
            assert model.nodes.get_T(k) == pytest.approx(chain_temperature(k), abs=1e-6)
