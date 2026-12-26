"""Formula classes and the Formulas collection."""

import math

import pycanha_core as pcc
import pytest

Entity = pcc.parameters.Entity
ExpressionFormula = pcc.parameters.ExpressionFormula
FormulaKind = pcc.parameters.FormulaKind
Formulas = pcc.parameters.Formulas
Node = pcc.tmm.Node
Origin = pcc.parameters.Origin
Parameters = pcc.parameters.Parameters
ThermalMathematicalModel = pcc.tmm.ThermalMathematicalModel
ThermalNetwork = pcc.tmm.ThermalNetwork


@pytest.fixture
def tmm_with_params():
    """TMM with nodes, couplings and the parameters 'k' and 'offset'."""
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
    tmm.parameters.add_parameter("offset", 2.0)
    return tmm


class TestExpressionFormula:
    def test_a_parameter(self, tmm_with_params):
        tmm = tmm_with_params
        entity = Entity.gl(tmm.network, 1, 2)
        formula = ExpressionFormula(entity, tmm.parameters, "k")
        assert formula.entity == entity
        assert formula.expression == "k"
        assert formula.kind == FormulaKind.PARAMETERS
        assert formula.origin == Origin.USER
        assert formula.parameter_dependencies == ["k"]
        assert formula.entity_dependencies == []
        assert formula.table_dependencies == []
        assert formula.get_value() == 25.0

        tmm.parameters.set_parameter("k", 50.0)
        assert formula.get_value() == 50.0

    def test_a_constant(self, tmm_with_params):
        formula = ExpressionFormula(Entity.qi(tmm_with_params.network, 1), 999.0)
        assert formula.kind == FormulaKind.CONSTANT
        assert formula.get_value() == 999.0
        assert formula.expression == "999"

    def test_an_expression_of_parameters_and_its_derivatives(self, tmm_with_params):
        tmm = tmm_with_params
        formula = ExpressionFormula(Entity.gl(tmm.network, 1, 2), tmm.parameters, "k * offset**2")
        assert formula.parameter_dependencies == ["k", "offset"]
        assert formula.get_value() == pytest.approx(100.0)

        formula.calculate_derivatives()
        # d/dk = offset^2, d/doffset = 2 k offset.
        assert formula.get_derivative_values() == pytest.approx([4.0, 100.0])

    def test_an_expression_of_entities_needs_the_network(self, tmm_with_params):
        tmm = tmm_with_params
        target = Entity.qi(tmm.network, 1)
        text = "k * (T1 - T2) + GL(1,2)"
        formula = ExpressionFormula(target, tmm.parameters, text, tmm.network)
        assert formula.kind == FormulaKind.ENTITIES
        assert {e.string_representation() for e in formula.entity_dependencies} == {
            "T1",
            "T2",
            "GL(1,2)",
        }
        assert formula.get_value() == pytest.approx(25.0 * 100.0 + 10.0)
        with pytest.raises(ValueError, match="T1"):
            ExpressionFormula(target, tmm.parameters, text)

    @pytest.mark.parametrize("text", ["k +", "k * unknown", "unknown(k)", "k[0]"])
    def test_a_refused_expression(self, tmm_with_params, text):
        tmm = tmm_with_params
        with pytest.raises(ValueError):
            ExpressionFormula(Entity.qi(tmm.network, 1), tmm.parameters, text)

    def test_a_clone_is_independent(self, tmm_with_params):
        tmm = tmm_with_params
        formula = ExpressionFormula(Entity.qi(tmm.network, 1), tmm.parameters, "k + offset")
        clone = formula.clone()
        assert type(clone) is ExpressionFormula
        assert clone is not formula
        assert clone == formula  # same target
        assert clone.expression == "k + offset"

    def test_it_keeps_what_it_points_to_alive(self):
        def build():
            tmm = ThermalMathematicalModel("short_lived")
            tmm.add_node(1)
            tmm.nodes.set_T(1, 300.0)
            tmm.parameters.add_parameter("k", 2.0)
            return ExpressionFormula(
                tmm.entities.internal_heat(1), tmm.parameters, "k * T1", tmm.network
            )

        assert build().get_value() == pytest.approx(600.0)


class TestFormulas:
    def test_an_empty_collection(self):
        formulas = Formulas()
        assert len(formulas) == 0
        assert formulas.formulas == []
        assert formulas.network is None
        assert formulas.parameters is None

    def test_add_and_apply(self, tmm_with_params):
        tmm = tmm_with_params
        formulas = tmm.formulas
        formulas.add_formula(Entity.gl(tmm.network, 1, 2), "k")
        formulas.add_formula("QI1", "k + offset")
        formulas.add_formula("T2", 210.0)
        formulas.add_formula(Entity.c(tmm.network, 2), 5)
        assert len(formulas) == 4

        formulas.apply_formulas()

        assert tmm.conductive_couplings.get_coupling_value(1, 2) == 25.0
        assert tmm.nodes.get_qi(1) == 27.0
        assert tmm.nodes.get_T(2) == 210.0
        assert tmm.nodes.get_C(2) == 5.0

    def test_a_formula_object_is_added_by_copy(self, tmm_with_params):
        tmm = tmm_with_params
        formula = tmm.formulas.create_formula(Entity.qi(tmm.network, 1), "k / 5")
        assert len(tmm.formulas) == 0
        tmm.formulas.add_formula(formula)
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(1) == 5.0

    def test_a_target_takes_one_formula(self, tmm_with_params):
        formulas = tmm_with_params.formulas
        formulas.add_formula("QI1", "k")
        with pytest.raises(ValueError, match="QI1"):
            formulas.add_formula("QI1", 3.0)
        assert formulas.remove_formula("QI1") is True
        assert formulas.remove_formula("QI1") is False
        formulas.add_formula("QI1", 3.0)
        assert formulas.remove_formula(Entity.qi(tmm_with_params.network, 1)) is True

    def test_parametric_study(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("GL(1,2)", "k")
        for value in [5.0, 10.0, 20.0]:
            tmm.parameters.set_parameter("k", value)
            tmm.formulas.apply_formulas()
            assert tmm.conductive_couplings.get_coupling_value(1, 2) == value

    def test_formulas_run_in_insertion_order(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k")
        tmm.formulas.add_formula("QI2", "2 * QI1")
        tmm.formulas.apply_formulas()
        assert tmm.nodes.get_qi(2) == 50.0
        listed = tmm.formulas.formulas
        assert [f.entity.string_representation() for f in listed] == ["QI1", "QI2"]
        assert all(type(f) is ExpressionFormula for f in listed)

    def test_listed_formulas_outlive_the_model(self):
        def build():
            tmm = ThermalMathematicalModel("short_lived")
            tmm.add_node(1)
            tmm.nodes.set_T(1, 300.0)
            tmm.formulas.add_formula("QI1", "2 * T1")
            return tmm.formulas.formulas

        (formula,) = build()
        assert formula.get_value() == 600.0
        assert formula.entity_dependencies[0].get_value() == 300.0

    def test_compiled_and_validated_states(self, tmm_with_params):
        formulas = tmm_with_params.formulas
        formulas.add_formula("QI1", "k")
        assert not formulas.is_compiled_current()
        formulas.validate_for_execution()
        assert formulas.is_validation_current()
        formulas.compile_formulas()
        assert formulas.is_compiled_current()
        # Adding a formula edits the program; a new parameter makes it stale.
        formulas.add_formula("QI2", "2 * k")
        assert formulas.is_compiled_current()
        tmm_with_params.parameters.add_parameter("other", 1.0)
        assert not formulas.is_compiled_current()

    def test_validation_names_the_broken_formula(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "k * T2")
        tmm.nodes.remove_node(2)
        with pytest.raises(RuntimeError, match="QI1"):
            tmm.formulas.validate_for_execution()

    def test_derivatives_of_the_collection(self, tmm_with_params):
        tmm = tmm_with_params
        tmm.formulas.add_formula("QI1", "sin(k) + offset")
        tmm.formulas.calculate_derivatives()
        (formula,) = tmm.formulas.formulas
        formula.calculate_derivatives()
        assert formula.get_derivative_values() == pytest.approx([math.cos(25.0), 1.0])

    def test_the_derivative_parameter_registry(self, tmm_with_params):
        registry = tmm_with_params.formulas.parameters_with_derivatives
        registry.add_parameter("k")
        registry.add_parameter("offset")
        assert registry.contains("k") is True
        assert registry.parameter_names == ["k", "offset"]
        assert registry.remove_parameter("k") is True
        assert registry.contains("k") is False
        assert registry.parameter_names == ["offset"]


class TestInitializeAndFormulas:
    """initialize() compiles the formulas, solve() never does."""

    @staticmethod
    def one_node(k):
        """Node 1 with a load of 10 W and a coupling k to node 10, at 10 K."""
        tmm = ThermalMathematicalModel("one")
        node = Node(1)
        node.qi = 10.0
        tmm.add_node(node)
        boundary = Node(10)
        boundary.type = pcc.NodeType.BOUNDARY
        boundary.T = 10.0
        tmm.add_node(boundary)
        tmm.add_conductive_coupling(1, 10, k)
        tmm.parameters.add_parameter("k", k)
        tmm.formulas.add_formula("GL(1,10)", "k")
        return tmm

    def test_a_new_parameter_value_takes_effect_in_the_next_solve(self):
        tmm = self.one_node(5.0)
        solver = pcc.solvers.steady.SteadyState(tmm)
        solver.initialize()
        assert tmm.formulas.is_compiled_current()
        solver.solve()
        assert tmm.nodes.get_T(1) == pytest.approx(10.0 + 10.0 / 5.0)

        tmm.parameters.set_parameter("k", 10.0)
        assert solver.is_initialized()
        solver.solve()
        assert tmm.nodes.get_T(1) == pytest.approx(10.0 + 10.0 / 10.0)

    def test_a_change_that_needs_a_compile_is_refused_by_solve(self):
        tmm = self.one_node(5.0)
        solver = pcc.solvers.steady.SteadyState(tmm)
        assert solver.is_initialized() is False
        solver.initialize()
        assert solver.is_initialized() is True
        tmm.parameters.add_parameter("other", 1.0)
        assert solver.is_initialized() is False
        with pytest.raises(pcc.solvers.ModelChangedError, match="initialize"):
            solver.solve()
        solver.initialize()
        solver.solve()
        assert tmm.nodes.get_T(1) == pytest.approx(12.0)
        solver.deinitialize()
        assert solver.is_initialized() is False
