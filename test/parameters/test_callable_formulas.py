"""Formulas that run a Python function."""

import gc
import math
import weakref

import numpy as np
import pycanha_core as pcc
import pytest

CallableFormula = pcc.parameters.CallableFormula
FormulaKind = pcc.parameters.FormulaKind


@pytest.fixture
def model():
    """QI1 reads a parameter, a function sets QI2 from QI1, and QI3 reads QI2."""
    tmm = pcc.tmm.ThermalMathematicalModel("callable")
    for number in (1, 2, 3):
        tmm.add_node(number)
    tmm.parameters.add_parameter("gain", 3.0)
    tmm.formulas.add_formula("QI1", "gain")
    tmm.formulas.add_callable_formula("QI2", lambda: 10.0 * tmm.nodes.get_qi(1))
    tmm.formulas.add_formula("QI3", "QI2 + 1")
    return tmm


def test_it_runs_at_its_position_in_the_list(model):
    model.formulas.apply_formulas()
    assert model.nodes.get_qi(2) == 30.0
    assert model.nodes.get_qi(3) == 31.0
    model.parameters.set_parameter("gain", 4.0)
    model.formulas.apply_formulas()
    assert model.nodes.get_qi(3) == 41.0


def test_it_lists_no_inputs_and_has_no_derivatives(model):
    formula = model.formulas.find("QI2")
    assert type(formula) is CallableFormula
    assert formula.kind == FormulaKind.CALLABLE
    assert formula.parameter_dependencies == []
    assert formula.entity_dependencies == []
    assert math.isnan(formula.get_value())
    model.formulas.calculate_derivatives()
    assert formula.get_derivative_values() is None
    model.formulas.apply_formulas()
    assert formula.get_value() == 30.0


def test_a_formula_object_and_its_clone_share_the_function(model):
    calls = []

    def function():
        calls.append(1)
        return 7

    formula = CallableFormula(model.entities.solar_heat(1), function)
    assert formula.function is function
    assert formula.clone().function is function
    model.formulas.add_formula(formula)
    del formula
    model.formulas.apply_formulas()
    assert model.nodes.get_qs(1) == 7.0
    assert calls == [1]
    assert model.formulas.find("QS1").function is function


def test_an_exception_reaches_the_caller(model):
    class Broken(Exception):
        pass

    def broken():
        raise Broken("on purpose")

    model.formulas.add_callable_formula(model.entities.other_heat(1), broken)
    with pytest.raises(Broken, match="on purpose"):
        model.formulas.apply_formulas()
    # The formulas run again once it is gone.
    assert model.formulas.remove_formula("QR1")
    model.formulas.apply_formulas()
    assert model.nodes.get_qi(3) == 31.0


def test_an_exception_reaches_the_caller_of_a_solve(basic_tmm):
    def broken():
        raise KeyError("missing")

    basic_tmm.formulas.add_callable_formula("QI15", broken)
    solver = pcc.solvers.steady.SteadyState(basic_tmm)
    solver.initialize()
    with pytest.raises(KeyError, match="missing"):
        solver.solve()
    assert solver.report().status == pcc.solvers.SolveStatus.FAILED
    basic_tmm.formulas.remove_formula("QI15")
    solver.max_iterations = 100
    solver.solve()
    assert solver.converged


@pytest.mark.parametrize(
    ("bad", "name"), [("text", "str"), (None, "NoneType"), (object(), "object")]
)
def test_a_result_that_is_no_number_names_its_formula(model, bad, name):
    message = f"The function of the formula of QR1 returned {name} where a float was expected"
    model.formulas.add_callable_formula("QR1", lambda: bad)
    with pytest.raises(TypeError, match=message):
        model.formulas.apply_formulas()
    model.formulas.remove_formula("QR1")
    model.formulas.add_formula(CallableFormula(model.entities.other_heat(1), lambda: bad))
    with pytest.raises(TypeError, match=message):
        model.formulas.apply_formulas()


@pytest.mark.parametrize("number", [np.float32(2.5), np.int64(2), 2])
def test_a_numpy_number_is_a_result(model, number):
    model.formulas.add_callable_formula("QR1", lambda: number)
    model.formulas.apply_formulas()
    assert model.nodes.get_qr(1) == number


def test_something_that_cannot_be_called_is_refused(model):
    with pytest.raises(TypeError):
        model.formulas.add_callable_formula("QR1", 3.0)


class Holder:
    """A function that refers back to its model."""

    def __init__(self, model):
        self.model = model

    def heat(self):
        return 1.0


class TestCycles:
    @staticmethod
    def collected(probe):
        gc.collect()
        return probe() is None

    def test_a_function_that_refers_to_its_mathematical_model(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)
        holder = Holder(tmm)
        tmm.formulas.add_callable_formula("QI1", holder.heat)
        probe = weakref.ref(holder)
        del tmm, holder
        assert self.collected(probe)

    def test_a_function_that_refers_to_its_thermal_model(self):
        tm = pcc.tmm.ThermalModel("model")
        tm.tmm.add_node(1)
        holder = Holder(tm)
        tm.formulas.add_callable_formula("QI1", holder.heat)
        probe = weakref.ref(holder)
        del tm, holder
        assert self.collected(probe)

    def test_a_function_that_refers_to_both(self):
        tm = pcc.tmm.ThermalModel("model")
        tmm = tm.tmm
        tmm.add_node(1)
        holder = Holder((tm, tmm))
        tmm.formulas.add_callable_formula("QI1", holder.heat)
        probe = weakref.ref(holder)
        del tm, tmm, holder
        assert self.collected(probe)

    def test_a_formula_object_added_to_the_model(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)
        holder = Holder(tmm)
        formula = CallableFormula(tmm.entities.internal_heat(1), holder.heat)
        tmm.formulas.add_formula(formula)
        probe = weakref.ref(holder)
        del tmm, holder
        # The object still holds the function.
        gc.collect()
        assert probe() is not None
        assert formula.function() == 1.0
        del formula
        assert self.collected(probe)

    def test_a_removed_formula_lets_its_function_go(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)
        holder = Holder(None)
        probe = weakref.ref(holder)
        tmm.formulas.add_callable_formula("QI1", holder.heat)
        del holder
        gc.collect()
        assert probe() is not None
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == 1.0
        assert tmm.formulas.remove_formula("QI1")
        tmm.formulas.compile_formulas()
        assert self.collected(probe)

    def test_a_model_in_use_keeps_its_functions(self):
        tm = pcc.tmm.ThermalModel("model")
        tm.tmm.add_node(1)
        tm.formulas.add_callable_formula("QI1", Holder(tm).heat)
        for _ in range(3):
            gc.collect()
        tm.formulas.apply_formulas()
        assert tm.tmm.nodes.get_qi(1) == 1.0
