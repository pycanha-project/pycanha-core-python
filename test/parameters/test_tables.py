"""Tables of a Parameters store."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

LookupTable1D = pcc.tmm.LookupTable1D
Extrapolation = pcc.ExtrapolationMethod
Interpolation = pcc.InterpolationMethod
Origin = pcc.parameters.Origin
Parameters = pcc.parameters.Parameters
TableGeneration = pcc.parameters.TableGeneration


def linear_table(extrapolation=Extrapolation.CONSTANT, interpolation=Interpolation.LINEAR):
    """y = 10 x on [1, 3]."""
    return LookupTable1D(
        np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]), interpolation, extrapolation
    )


def periodic_table():
    """A load over a period of 100 s, uneven steps."""
    return LookupTable1D(
        np.array([0.0, 25.0, 60.0, 100.0]),
        np.array([3.0, 8.0, -1.0, 3.0]),
        Interpolation.LINEAR,
        Extrapolation.PERIODIC,
    )


@pytest.fixture
def parameters():
    return Parameters()


def test_add_and_read(parameters):
    parameters.add_table("cp_al", linear_table())
    assert parameters.has_table("CP_AL")  # whatever the case
    assert parameters.table_names() == ["cp_al"]
    table = parameters.table("cp_al")
    assert table.name == "cp_al"
    assert table.origin == Origin.USER
    assert table.evaluated_at == ""
    assert table.evaluate(1.5) == pytest.approx(15.0)
    assert table.evaluate(5.0) == pytest.approx(30.0)
    assert table.slope(1.5) == pytest.approx(10.0)
    assert table.slope(5.0) == 0.0
    np.testing.assert_array_equal(table.lookup_table.x, [1.0, 2.0, 3.0])


def test_a_table_read_before_outlives_its_removal(parameters):
    parameters.add_table("k", linear_table())
    table = parameters.find_table("k")
    lookup = table.lookup_table
    assert parameters.remove_table("k") is True
    assert parameters.remove_table("k") is False
    assert parameters.find_table("k") is None
    with pytest.raises(IndexError):
        parameters.table("k")
    del table
    assert lookup.evaluate(2.5) == pytest.approx(25.0)


@pytest.mark.parametrize("name", ["T", "gl", "Qi", "time", "sin", "pi", "max", "T10", "gain", "2k"])
def test_refused_names(parameters, name):
    parameters.add_parameter("gain", 1.0)
    with pytest.raises(ValueError):
        parameters.add_table(name, linear_table())


def test_writing_to_the_data_of_a_table_changes_no_table(parameters):
    parameters.add_table("k", linear_table())
    table = parameters.table("k")

    # More points than the table has, then the same number, in place.
    data = table.lookup_table
    x = np.linspace(1.0, 3.0, 100_001)
    data.set_data(x, 7.0 * x)
    assert data.evaluate(1.5) == pytest.approx(10.5)
    table.lookup_table.assign_y(np.array([0.0, 0.0, 0.0]))

    for read in (table, parameters.table("k")):
        np.testing.assert_array_equal(read.lookup_table.y, [10.0, 20.0, 30.0])
        for argument in (1.0, 1.5, 2.999):
            assert read.evaluate(argument) == pytest.approx(10.0 * argument)
            assert read.slope(argument) == pytest.approx(10.0)


def test_a_table_gets_more_points(parameters):
    parameters.add_table("k", linear_table())
    assert parameters.remove_table("k")
    x = np.array([1.0, 1.5, 2.0, 3.0])
    parameters.add_table("k", LookupTable1D(x, 2.0 * x))
    assert parameters.table("k").evaluate(2.5) == pytest.approx(5.0)
    assert parameters.table("k").slope(2.5) == pytest.approx(2.0)


def test_values_are_edited_in_place(parameters):
    parameters.add_table("k", linear_table())
    parameters.set_table_values("k", np.array([1.0, 2.0, 4.0]))
    assert parameters.table("k").evaluate(2.5) == pytest.approx(3.0)
    parameters.set_table_x("k", np.array([0.0, 1.0, 2.0]))
    assert parameters.table("k").evaluate(1.5) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        parameters.set_table_values("k", np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        parameters.set_table_x("k", np.array([0.0, 2.0, 1.0]))
    assert parameters.table("k").evaluate(1.5) == pytest.approx(3.0)


def test_generated_tables_follow_the_ranks(parameters):
    def generate(origin, name):
        return parameters.add_generated_table(origin, name, linear_table())

    parameters.add_table("k_user", linear_table())
    assert generate(Origin.CONDUCTION_BUILDER, "k_user") == TableGeneration.KEPT_USER
    assert generate(Origin.ESATAN_TMM_READER, "k") == TableGeneration.ADDED
    assert generate(Origin.CONDUCTION_BUILDER, "k") == TableGeneration.KEPT_FILE
    assert generate(Origin.ETMS_READER, "k") == TableGeneration.OVERWRITTEN
    assert parameters.table("k").origin == Origin.ETMS_READER
    with pytest.raises(ValueError):
        generate(Origin.USER, "k_new")


def test_periodic_tables(parameters):
    parameters.add_table("load", periodic_table())
    table = parameters.table("load")
    # A fifth of the first segment, two periods later and three before.
    assert table.evaluate(205.0) == pytest.approx(4.0)
    assert table.evaluate(-295.0) == pytest.approx(4.0)
    assert table.slope(-10.0) == pytest.approx(0.1)
    assert table.evaluate(100.0) == 3.0
    with pytest.raises(ValueError):
        parameters.set_table_values("load", np.array([3.0, 8.0, -1.0, 4.0]))
    with pytest.raises(ValueError):
        linear_table(Extrapolation.PERIODIC)
    with pytest.raises(ValueError):
        linear_table().extrapolation_method = Extrapolation.PERIODIC


def test_a_lookup_table_is_assigned_in_place():
    table = linear_table()
    table.assign_y(np.array([1.0, 2.0, 3.0]))
    table.assign_x(np.array([10.0, 20.0, 30.0]))
    assert table.evaluate(15.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        table.assign_x(np.array([1.0, 2.0]))


class TestInAModel:
    @pytest.fixture
    def model(self):
        tmm = pcc.tmm.ThermalMathematicalModel("tables")
        for number in (1, 2, 3):
            node = pcc.tmm.Node(number)
            node.T = float(number)
            tmm.add_node(node)
        return tmm

    def test_a_table_evaluated_at_the_time(self, model):
        parameters = model.parameters
        parameters.add_table("heater", linear_table(), evaluated_at="time")
        assert parameters.is_internal_parameter("heater")
        model.formulas.add_formula("QI1", "2 * heater")
        model.time = 2.5
        model.callback_transient_time_change()
        assert parameters.get_parameter("heater") == pytest.approx(25.0)
        assert model.nodes.get_qi(1) == pytest.approx(50.0)
        with pytest.raises(ValueError):
            parameters.add_table("bad", linear_table(), "missing")

    def test_formulas_call_tables(self, model):
        model.parameters.add_table("cp", linear_table())
        model.parameters.add_parameter("t_ref", 1.0)
        model.formulas.add_formula("C1", "0.5 * cp((T1 + T2) / 2)")
        model.formulas.add_formula("C2", "cp(2 * t_ref)")
        model.formulas.apply_formulas()
        assert model.nodes.get_C(1) == pytest.approx(7.5)
        formula = model.formulas.find("C2")
        assert formula.table_dependencies == ["cp"]
        formula.calculate_derivatives()
        assert formula.get_derivative_values() == pytest.approx([20.0])

        # New values reach the compiled formulas; removing the table does not
        # go unnoticed.
        model.parameters.set_table_values("cp", np.array([0.0, 4.0, 8.0]))
        assert model.formulas.is_compiled_current()
        model.formulas.apply_formulas()
        assert model.nodes.get_C(1) == pytest.approx(1.0)
        model.parameters.remove_table("cp")
        with pytest.raises(RuntimeError, match="cp"):
            model.formulas.apply_formulas()

    def test_queries_outside_the_range_are_recorded(self, model):
        model.parameters.add_table("cp", linear_table())
        model.formulas.add_formula("C1", "cp(T3 * 10)")
        model.formulas.apply_formulas()
        (outside,) = model.parameters.table_ranges()
        assert outside.table == "cp"
        assert outside.first_argument == pytest.approx(30.0)
        assert (outside.x_min, outside.x_max) == (1.0, 3.0)
        assert outside.min_argument == outside.max_argument == pytest.approx(30.0)
        assert not math.isnan(outside.first_time)
        model.parameters.reset_table_ranges()
        assert model.parameters.table_ranges() == []

    def test_a_table_cannot_be_added_during_a_solve(self, model):
        model.formulas.compile_formulas()
        model.formulas.lock_parameters_for_execution()
        with pytest.raises(RuntimeError):
            model.parameters.add_table("k", linear_table())
        model.formulas.unlock_parameters()
        model.parameters.add_table("k", linear_table())
