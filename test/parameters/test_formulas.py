"""Test bindings for Formula, ExpressionFormula, CallableFormula and Formulas."""

import gc
import math

import numpy as np
import pycanha_core as pcc
import pytest

CallableFormula = pcc.parameters.CallableFormula
Entity = pcc.parameters.Entity
ExpressionFormula = pcc.parameters.ExpressionFormula
Formula = pcc.parameters.Formula
FormulaKind = pcc.parameters.FormulaKind
Formulas = pcc.parameters.Formulas
LookupTable1D = pcc.tmm.LookupTable1D
Node = pcc.tmm.Node
ThermalMathematicalModel = pcc.tmm.ThermalMathematicalModel


@pytest.fixture
def tmm_with_params():
    """TMM with nodes, couplings and a parameter 'k'."""
    tmm = ThermalMathematicalModel("formula_test")
    n1 = Node(1)
    n1.T = 300.0
    n1.qi = 50.0
    n2 = Node(2)
    n2.T = 200.0
    tmm.add_node(n1)
    tmm.add_node(n2)
    tmm.add_conductive_coupling(1, 2, 10.0)
    tmm.parameters.add_parameter("k", 25.0)
    return tmm


# ---------------------------------------------------------------------------
# ExpressionFormula on its own
# ---------------------------------------------------------------------------
class TestExpressionFormula:
    def test_parameters_formula(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        formula = ExpressionFormula(Entity.qi(tmm.network, 1), tmm.parameters, "k + offset")

        assert isinstance(formula, Formula)
        assert formula.kind == FormulaKind.PARAMETERS
        assert formula.expression == "k + offset"
        assert formula.parameter_dependencies == ["k", "offset"]
        assert formula.entity.string_representation() == "QI1"
        assert formula.get_value() == pytest.approx(27.0)

        tmm.parameters.set_parameter("k", 30.0)
        assert formula.get_value() == pytest.approx(32.0)

    def test_derivatives(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        formula = ExpressionFormula(Entity.gl(tmm.network, 1, 2), tmm.parameters, "k * offset")

        formula.calculate_derivatives()

        assert formula.get_derivative_values() == pytest.approx([2.0, 25.0])

    def test_constant_formula(self, tmm_with_params):
        formula = ExpressionFormula(Entity.qi(tmm_with_params.network, 1), 12.5)
        assert formula.kind == FormulaKind.CONSTANT
        assert formula.get_value() == pytest.approx(12.5)

    def test_entities_formula_reads_the_network(self, tmm_with_params):
        tmm = tmm_with_params
        formula = ExpressionFormula(
            Entity.qi(tmm.network, 2), tmm.parameters, "0.5 * T1", tmm.network
        )
        assert formula.kind == FormulaKind.ENTITIES
        assert [e.string_representation() for e in formula.entity_dependencies] == ["T1"]
        assert formula.get_value() == pytest.approx(150.0)

    def test_refused_expression(self, tmm_with_params):
        tmm = tmm_with_params
        with pytest.raises(ValueError):
            ExpressionFormula(Entity.qi(tmm.network, 1), tmm.parameters, "k +")

    def test_clone(self, tmm_with_params):
        tmm = tmm_with_params
        formula = ExpressionFormula(Entity.qi(tmm.network, 1), tmm.parameters, "2 * k")
        copy = formula.clone()
        assert isinstance(copy, ExpressionFormula)
        assert copy.expression == formula.expression
        assert copy.get_value() == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# CallableFormula
# ---------------------------------------------------------------------------
class TestCallableFormula:
    def test_construction(self, tmm_with_params):
        def power():
            return 7.0

        formula = CallableFormula(Entity.qi(tmm_with_params.network, 1), power)
        assert formula.kind == FormulaKind.CALLABLE
        assert formula.function is power
        assert formula.parameter_dependencies == []
        assert formula.get_derivative_values() is None
        # The last value written: none yet.
        assert math.isnan(formula.get_value())

    def test_added_by_copy(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula(CallableFormula(Entity.qi(tmm.network, 1), lambda: 7.0))
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == pytest.approx(7.0)
        assert tmm.formulas.find("QI1").get_value() == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# Formulas collection
# ---------------------------------------------------------------------------
class TestFormulas:
    def test_construction(self):
        formulas = Formulas()
        assert len(formulas) == 0
        assert formulas.size() == 0
        assert formulas.active is True

    def test_add_and_apply(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        formulas = tmm.formulas

        assert formulas.add_formula("GL(1,2)", "k") is None
        formulas.add_formula(Entity.qi(tmm.network, 1), "k + offset")
        formulas.add_formula("T2", 210.0)
        formulas.apply_formulas()

        assert len(formulas) == 3
        assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(25.0)
        assert tmm.nodes.get_qi(1) == pytest.approx(27.0)
        assert tmm.nodes.get_T(2) == pytest.approx(210.0)

    def test_parametric_study(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula(Entity.gl(tmm.network, 1, 2), "k")

        for value in [5.0, 10.0, 20.0]:
            tmm.parameters.set_parameter("k", value)
            tmm.formulas.apply_formulas()
            assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(value)

    def test_a_target_takes_one_formula(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k")
        with pytest.raises(ValueError):
            tmm.formulas.add_formula("QI1", "2 * k")
        with pytest.raises(ValueError):
            tmm.formulas.add_formula("QI1", 1.0)

    def test_create_formula_does_not_add(self, tmm_with_params):
        tmm = tmm_with_params
        formula = tmm.formulas.create_formula(Entity.qi(tmm.network, 1), "k * T2")
        assert isinstance(formula, ExpressionFormula)
        assert formula.kind == FormulaKind.ENTITIES
        assert len(tmm.formulas) == 0

        tmm.formulas.add_formula(formula)
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == pytest.approx(25.0 * 200.0)

    def test_find_contains_remove(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k")
        entity = Entity.qi(tmm.network, 1)

        assert tmm.formulas.contains("QI1")
        assert tmm.formulas.contains(entity)
        assert tmm.formulas.find("QI2") is None
        found = tmm.formulas.find(entity)
        assert isinstance(found, ExpressionFormula)
        assert found.expression == "k"

        assert tmm.formulas.remove_formula("QI1") is True
        assert tmm.formulas.remove_formula(entity) is False
        assert not tmm.formulas.contains("QI1")

    def test_formulas_list_in_insertion_order(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI2", "k")
        tmm.formulas.add_formula("QI1", 3.0)
        flist = tmm.formulas.formulas
        assert isinstance(flist, list)
        assert [f.entity.string_representation() for f in flist] == ["QI2", "QI1"]

    def test_a_formula_keeps_its_model_alive(self):
        def make():
            model = ThermalMathematicalModel("kept")
            model.add_node(1)
            model.parameters.add_parameter("k", 4.0)
            model.formulas.add_formula("QI1", "2 * k")
            return model.formulas.find("QI1")

        formula = make()
        assert formula.get_value() == pytest.approx(8.0)
        assert formula.entity.string_representation() == "QI1"

    def test_a_created_formula_and_its_entity_keep_their_model_alive(self):
        def make():
            model = ThermalMathematicalModel("kept")
            model.add_node(1)
            model.parameters.add_parameter("k", 4.0)
            return model.formulas.create_formula(model.entity("QI1"), "3 * k")

        formula = make()
        gc.collect()
        assert formula.get_value() == pytest.approx(12.0)
        entity = formula.entity
        del formula
        gc.collect()
        assert entity.exists()
        assert entity.get_value() == pytest.approx(0.0)

    def test_inactive_formulas_leave_their_targets(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k")
        tmm.formulas.active = False
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == pytest.approx(50.0)
        tmm.formulas.active = True
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == pytest.approx(25.0)

    def test_calculate_derivatives(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        tmm.formulas.add_formula("QI1", "k + offset")
        tmm.formulas.apply_formulas()
        tmm.formulas.calculate_derivatives()

        # As in 0.24: the formulas the collection hands out carry their
        # derivatives, with no calculate_derivatives() call of their own.
        stored_formula = tmm.formulas.formulas[0]
        assert stored_formula.get_derivative_values() == pytest.approx([1.0, 1.0])
        assert tmm.formulas.find("QI1").get_derivative_values() == pytest.approx([1.0, 1.0])

    def test_derivatives_follow_the_parameters(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k * k")
        assert tmm.formulas.find("QI1").get_derivative_values() == pytest.approx([50.0])
        tmm.parameters.set_parameter("k", 3.0)
        assert tmm.formulas.find("QI1").get_derivative_values() == pytest.approx([6.0])

    def test_formulas_without_derivatives(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k * T2")
        tmm.formulas.add_callable_formula("QI2", lambda: 1.0)
        assert tmm.formulas.find("QI1").get_derivative_values() == []
        assert tmm.formulas.find("QI2").get_derivative_values() is None

    def test_dependencies(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        tmm.formulas.add_formula("QI1", "k + offset")
        tmm.formulas.add_formula("QI2", "k * T1")

        deps = tmm.formulas.dependencies()
        assert set(deps.parameters) == {"k", "offset"}
        assert [e.string_representation() for e in deps.parameters["k"]] == ["QI1", "QI2"]
        t1 = Entity.t(tmm.network, 1)
        assert [e.string_representation() for e in deps.entities[t1]] == ["QI2"]
        assert deps.tables == {}

    def test_validation_names_a_broken_formula(self, tmm_with_params):
        tmm = tmm_with_params
        table = LookupTable1D(np.array([200.0, 400.0]), np.array([100.0, 200.0]))
        tmm.parameters.add_table("k_al", table)
        tmm.formulas.add_formula("GL(1,2)", "0.1 * k_al(T1)")
        tmm.formulas.validate_for_execution()
        assert tmm.formulas.is_validation_current()

        assert tmm.parameters.remove_table("k_al") is True
        assert not tmm.formulas.is_validation_current()
        with pytest.raises(RuntimeError, match="GL"):
            tmm.formulas.validate_for_execution()

    def test_derivative_parameter_registry(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.parameters.add_parameter("offset", 2.0)
        registry = tmm.formulas.parameters_with_derivatives

        registry.add_parameter("k")
        registry.add_parameter("offset")

        assert registry.contains("k") is True
        assert registry.parameter_names == ["k", "offset"]

        registry.remove_parameter("k")

        assert registry.contains("k") is False
        assert registry.parameter_names == ["offset"]


# ---------------------------------------------------------------------------
# Callable formulas in the collection
# ---------------------------------------------------------------------------
class TestCallableFormulas:
    def test_add_and_apply(self, tmm_with_params):
        tmm = tmm_with_params
        calls = []

        def power():
            calls.append(1)
            return 42.0

        tmm.formulas.add_callable_formula("QI1", power)
        tmm.formulas.add_callable_formula(Entity.qi(tmm.network, 2), lambda: 2 * 3)
        tmm.formulas.apply_formulas()

        assert calls == [1]
        assert tmm.nodes.get_qi(1) == pytest.approx(42.0)
        assert tmm.nodes.get_qi(2) == pytest.approx(6.0)
        stored = tmm.formulas.find("QI1")
        assert isinstance(stored, CallableFormula)
        assert stored.function is power

    def test_a_later_formula_reads_its_result(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_callable_formula("QI1", lambda: 4.0)
        tmm.formulas.add_formula("QI2", "QI1 * 2")
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(2) == pytest.approx(8.0)

    def test_a_function_that_returns_no_number(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_callable_formula("QI1", lambda: None)
        with pytest.raises(TypeError, match="QI1.*NoneType"):
            tmm.formulas.apply_formulas()

    def test_an_exception_reaches_the_caller(self, tmm_with_params):
        tmm = tmm_with_params

        def broken():
            raise ZeroDivisionError("from the formula")

        tmm.formulas.add_callable_formula("QI1", broken)
        with pytest.raises(ZeroDivisionError, match="from the formula"):
            tmm.formulas.apply_formulas()

    def test_runs_in_the_callbacks_of_a_solve(self):
        """A heat load written by a Python function is applied by the steady solver."""
        model = ThermalMathematicalModel("callable_in_solve")
        diffusive = Node(1)
        diffusive.T = 273.15
        boundary = Node(2)
        boundary.type = pcc.tmm.NodeType.BOUNDARY
        boundary.T = 300.0
        model.add_node(diffusive)
        model.add_node(boundary)
        model.add_conductive_coupling(1, 2, 0.5)
        model.parameters.add_parameter("scale", 2.0)
        calls = []

        def heater():
            calls.append(1)
            return 10.0 * model.parameters.get_parameter("scale")

        model.formulas.add_callable_formula("QI1", heater)
        solver = pcc.solvers.steady.SteadyState(model)
        solver.initialize()
        solver.solve()

        assert solver.converged
        assert calls
        assert model.nodes.get_T(1) == pytest.approx(300.0 + 20.0 / 0.5)
