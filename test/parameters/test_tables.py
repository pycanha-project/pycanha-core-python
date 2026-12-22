"""Test bindings for the tables of Parameters and their use from formulas."""

import numpy as np
import pycanha_core as pcc
import pytest

LookupTable1D = pcc.tmm.LookupTable1D
Node = pcc.tmm.Node
Parameters = pcc.parameters.Parameters
Table = pcc.parameters.Table


def ramp(interpolation=pcc.tmm.InterpolationMethod.LINEAR):
    """y = 10 x on [0, 10]."""
    return LookupTable1D(np.array([0.0, 5.0, 10.0]), np.array([0.0, 50.0, 100.0]), interpolation)


class TestTables:
    def test_add_and_read_back(self):
        params = Parameters()
        params.add_table("load", ramp())

        assert params.has_table("load")
        assert params.has_table("LOAD")
        assert params.table_names() == ["load"]
        table = params.table("load")
        assert isinstance(table, Table)
        assert table.name == "load"
        assert table.evaluated_at == ""
        assert table.evaluate(2.5) == pytest.approx(25.0)
        assert table.slope(2.5) == pytest.approx(10.0)
        np.testing.assert_allclose(table.lookup_table.x, [0.0, 5.0, 10.0])

    def test_missing_table(self):
        params = Parameters()
        assert params.find_table("load") is None
        assert params.has_table("load") is False
        assert params.remove_table("load") is False
        with pytest.raises(IndexError):
            params.table("load")

    def test_a_name_is_shared_with_the_parameters(self):
        params = Parameters()
        params.add_parameter("k", 1.0)
        with pytest.raises(ValueError):
            params.add_table("k", ramp())
        with pytest.raises(ValueError):
            params.add_table("T", ramp())

    def test_table_returns_a_copy(self):
        params = Parameters()
        params.add_table("load", ramp())
        copy = params.table("load")
        params.set_table_values("load", np.array([0.0, 5.0, 10.0]))

        assert copy.evaluate(10.0) == pytest.approx(100.0)
        assert params.table("load").evaluate(10.0) == pytest.approx(10.0)

    def test_values_and_x_are_written_in_place(self):
        params = Parameters()
        params.add_table("load", ramp())
        params.set_table_x("load", np.array([0.0, 1.0, 2.0]))
        assert params.table("load").evaluate(1.5) == pytest.approx(75.0)

        with pytest.raises(ValueError):
            params.set_table_values("load", np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            params.set_table_x("load", np.array([0.0, 2.0, 1.0]))
        np.testing.assert_allclose(params.table("load").lookup_table.x, [0.0, 1.0, 2.0])

    def test_writing_the_lookup_table_of_a_table_changes_nothing(self):
        """The table keeps the slope of every segment: its data is not writable from outside."""
        params = Parameters()
        params.add_table("k", LookupTable1D(np.array([0.0, 1.0]), np.array([0.0, 1.0])))
        table = params.table("k")

        table.lookup_table.set_data(np.array([0.0, 1.0]), np.array([0.0, 10.0]))

        assert table.evaluate(0.5) == pytest.approx(0.5)
        np.testing.assert_allclose(table.lookup_table.y, [0.0, 1.0])
        assert params.table("k").evaluate(0.5) == pytest.approx(0.5)

    def test_resizing_the_lookup_table_of_a_table_is_harmless(self):
        params = Parameters()
        params.add_table("k", LookupTable1D(np.array([0.0, 1.0]), np.array([0.0, 1.0])))
        table = params.table("k")
        lookup = table.lookup_table
        x = np.linspace(0.0, 1.0, 2_000_001)
        lookup.set_data(x, 3.0 * x)

        assert lookup.size == 2_000_001
        assert lookup.evaluate(0.999999) == pytest.approx(2.999997)
        assert table.lookup_table.size == 2
        assert table.evaluate(0.999999) == pytest.approx(0.999999)
        assert table.slope(0.5) == pytest.approx(1.0)

    def test_remove(self):
        params = Parameters()
        params.add_table("load", ramp())
        assert params.remove_table("load") is True
        assert params.table_names() == []

    def test_evaluated_at_a_parameter_is_published(self):
        params = Parameters()
        params.add_parameter("x", 2.0)
        params.add_table("load", ramp(), "x")
        assert params.table("load").evaluated_at == "x"

        params.update_evaluated_tables()
        assert params.get_parameter("load") == pytest.approx(20.0)

        params.set_parameter("x", 7.5)
        params.update_evaluated_tables()
        assert params.get_parameter("load") == pytest.approx(75.0)


class TestTablesInFormulas:
    def test_a_table_called_at_a_temperature(self):
        model = pcc.tmm.ThermalMathematicalModel("conductivity")
        for number, temperature in ((1, 2.0), (2, 4.0)):
            node = Node(number)
            node.T = temperature
            model.add_node(node)
        model.add_conductive_coupling(1, 2, 1.0)
        model.parameters.add_table("k", ramp())
        model.formulas.add_formula("GL(1,2)", "0.5 * k((T1 + T2) / 2)")
        model.formulas.apply_formulas()

        assert model.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(15.0)
        assert model.formulas.find("GL(1,2)").table_dependencies == ["k"]
        assert model.formulas.find("GL(1,2)").kind == pcc.parameters.FormulaKind.ENTITIES

    def test_a_table_evaluated_at_time_drives_a_transient(self):
        tm = pcc.tmm.ThermalModel("load_against_time")
        model = tm.tmm
        diffusive = Node(1)
        diffusive.T = 300.0
        diffusive.C = 100.0
        boundary = Node(2)
        boundary.type = pcc.tmm.NodeType.BOUNDARY
        boundary.T = 300.0
        model.add_node(diffusive)
        model.add_node(boundary)
        model.add_conductive_coupling(1, 2, 1.0)
        model.parameters.add_table("load", ramp(), "time")
        model.formulas.add_formula("QI1", "load")

        seen = []
        tm.callbacks.after_timestep = lambda context: seen.append(
            (model.time, model.nodes.get_qi(1))
        )
        solver = tm.solvers.transient.crank_nicolson
        solver.set_settings(pcc.solvers.Settings(tolerance=1e-9, max_iterations=20))
        solver.set_simulation_time(0.0, 2.0, 0.5, 0.5)
        solver.initialize()
        solver.solve()

        assert len(seen) >= 4
        for time, load in seen:
            assert load == pytest.approx(10.0 * time)
