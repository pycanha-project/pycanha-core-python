"""Test bindings for origins, generated tables and formulas, templates and table ranges."""

import numpy as np
import pycanha_core as pcc
import pytest

Entity = pcc.parameters.Entity
ExtrapolationMethod = pcc.tmm.ExtrapolationMethod
FormulaTemplate = pcc.parameters.FormulaTemplate
GeneratedFormula = pcc.parameters.GeneratedFormula
InterpolationMethod = pcc.tmm.InterpolationMethod
LookupTable1D = pcc.tmm.LookupTable1D
Origin = pcc.parameters.Origin
TableGeneration = pcc.parameters.TableGeneration


def table(x, y, extrapolation=ExtrapolationMethod.CONSTANT):
    return LookupTable1D(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        InterpolationMethod.LINEAR,
        extrapolation,
    )


@pytest.fixture
def chain():
    """Nodes 1-4 in a row, coupled 1-2, 2-3, 3-4, at 300, 310, 320, 330 K."""
    model = pcc.tmm.ThermalMathematicalModel("chain")
    for number in (1, 2, 3, 4):
        node = pcc.tmm.Node(number)
        node.T = 290.0 + 10.0 * number
        model.add_node(node)
    for first in (1, 2, 3):
        model.add_conductive_coupling(first, first + 1, 1.0)
    model.parameters.add_table("k_al", table([250.0, 350.0], [100.0, 200.0]))
    return model


class TestGeneratedTables:
    def test_origins_and_collisions(self):
        # A model's parameters hold "time", which a table can be evaluated at.
        model = pcc.tmm.ThermalMathematicalModel("loads")
        params = model.parameters
        params.add_table("user_table", table([0.0, 1.0], [0.0, 1.0]))
        assert params.table("user_table").origin == Origin.USER

        load = table([0.0, 10.0], [0.0, 5.0])
        assert params.add_generated_table(Origin.ORBITAL_LOADS, "qs_1", load, "time") == (
            TableGeneration.ADDED
        )
        assert params.table("qs_1").origin == Origin.ORBITAL_LOADS
        assert params.table("qs_1").evaluated_at == "time"
        assert params.add_generated_table(
            Origin.ESATAN_TMM_READER, "qs_1", table([0.0, 10.0], [1.0, 2.0])
        ) == TableGeneration.OVERWRITTEN
        assert params.table("qs_1").origin == Origin.ESATAN_TMM_READER
        assert params.table("qs_1").evaluate(10.0) == pytest.approx(2.0)

        assert params.add_generated_table(Origin.ORBITAL_LOADS, "user_table", load) == (
            TableGeneration.KEPT_USER
        )
        assert params.table("user_table").origin == Origin.USER

        with pytest.raises(ValueError):
            params.add_generated_table(Origin.USER, "other", load)


class TestPeriodicTables:
    def test_a_periodic_table_wraps_its_argument(self):
        periodic = table([0.0, 5.0, 10.0], [0.0, 50.0, 0.0], ExtrapolationMethod.PERIODIC)
        assert periodic.extrapolation_method == ExtrapolationMethod.PERIODIC
        assert periodic(12.5) == pytest.approx(25.0)
        assert periodic(-2.5) == pytest.approx(25.0)
        assert pcc.tmm.PERIODIC == ExtrapolationMethod.PERIODIC

    def test_unequal_ends_are_refused(self):
        ramp = table([0.0, 10.0], [0.0, 1.0])
        with pytest.raises(ValueError):
            ramp.extrapolation_method = ExtrapolationMethod.PERIODIC
        assert ramp.extrapolation_method == ExtrapolationMethod.CONSTANT

        params = pcc.parameters.Parameters()
        params.add_table(
            "orbit", table([0.0, 5.0, 10.0], [1.0, 2.0, 1.0], ExtrapolationMethod.PERIODIC)
        )
        with pytest.raises(ValueError):
            params.set_table_values("orbit", np.array([1.0, 2.0, 3.0]))
        params.set_table_values("orbit", np.array([4.0, 2.0, 4.0]))
        assert params.table("orbit").evaluate(20.0) == pytest.approx(4.0)
        assert params.table("orbit").evaluate(15.0) == pytest.approx(2.0)

    def test_assign_in_place(self):
        lookup = table([0.0, 1.0, 2.0], [0.0, 10.0, 20.0])
        lookup.assign_y(np.array([0.0, 1.0, 2.0]))
        lookup.assign_x(np.array([0.0, 2.0, 4.0]))
        assert lookup(3.0) == pytest.approx(1.5)
        with pytest.raises(ValueError):
            lookup.assign_x(np.array([0.0, 1.0]))
        with pytest.raises(ValueError):
            lookup.assign_x(np.array([0.0, 3.0, 2.0]))
        np.testing.assert_allclose(lookup.x, [0.0, 2.0, 4.0])


class TestTableRanges:
    def test_queries_outside_the_range_are_recorded(self, chain):
        chain.formulas.add_formula("GL(1,2)", "0.01 * k_al(T1)")
        chain.formulas.apply_formulas()
        assert chain.parameters.table_ranges() == []

        chain.nodes.set_T(1, 400.0)
        chain.formulas.apply_formulas()
        ranges = chain.parameters.table_ranges()
        assert [r.table for r in ranges] == ["k_al"]
        assert ranges[0].max_argument == pytest.approx(400.0)
        assert ranges[0].x_min == pytest.approx(250.0)
        assert ranges[0].x_max == pytest.approx(350.0)
        assert chain.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(2.0)

        chain.parameters.reset_table_ranges()
        assert chain.parameters.table_ranges() == []


class TestGeneratedFormulas:
    def test_collision_rules(self, chain):
        formulas = chain.formulas
        formulas.add_formula("GL(1,2)", 5.0)

        report = formulas.add_generated_formulas(
            Origin.CONDUCTION_BUILDER,
            [
                GeneratedFormula(Entity.gl(chain.network, 1, 2), "0.01 * k_al(T1)"),
                GeneratedFormula(Entity.gl(chain.network, 2, 3), "0.01 * k_al(T2)"),
                GeneratedFormula(Entity.gl(chain.network, 3, 4), "0.01 * unknown(T3)"),
            ],
        )
        assert report.added == 1
        assert report.kept_user == 1
        assert report.replaced == 0
        assert [f.target.string_representation() for f in report.failed] == ["GL(3,4)"]
        assert report.failed[0].message

        assert formulas.find("GL(1,2)").origin == Origin.USER
        assert formulas.find("GL(2,3)").origin == Origin.CONDUCTION_BUILDER

        again = formulas.add_generated_formulas(
            Origin.ETMS_READER,
            [GeneratedFormula(Entity.gl(chain.network, 2, 3), "0.02 * k_al(T2)")],
        )
        assert again.replaced == 1
        assert formulas.find("GL(2,3)").origin == Origin.ETMS_READER

        assert formulas.remove_formulas(Origin.ETMS_READER) == 1
        assert formulas.remove_formulas(Origin.ETMS_READER) == 0
        assert len(formulas) == 1

        with pytest.raises(ValueError):
            formulas.add_generated_formulas(Origin.USER, [])

    def test_a_template_writes_one_formula_per_value(self, chain):
        template = FormulaTemplate("GL({a},{b})", "{g} * k_al((T{a} + T{b}) / 2)")
        chain.formulas.add_formulas(
            template,
            {"a": np.array([1, 2, 3], dtype=np.int32), "b": np.array([2, 3, 4], dtype=np.int32)},
            {"g": np.array([0.01, 0.02, 0.03])},
        )
        chain.formulas.apply_formulas()

        assert len(chain.formulas) == 3
        # k_al at 305, 315, 325 K: 155, 165, 175.
        expected = {(1, 2): 0.01 * 155.0, (2, 3): 0.02 * 165.0, (3, 4): 0.03 * 175.0}
        for (first, second), value in expected.items():
            assert chain.conductive_couplings.get_coupling_value(first, second) == pytest.approx(
                value
            )
        assert chain.formulas.find("GL(2,3)").expression.startswith("0.02")
        assert chain.formulas.find("GL(2,3)").origin == Origin.USER

    def test_a_malformed_template_call_adds_nothing(self, chain):
        template = FormulaTemplate("QI{a}", "{g} * T{a}")
        with pytest.raises(ValueError):
            chain.formulas.add_formulas(
                template,
                {"a": np.array([1, 2], dtype=np.int32)},
                {"g": np.array([1.0, 2.0, 3.0])},
            )
        with pytest.raises(ValueError):
            chain.formulas.add_formulas(template, {"a": np.array([1, 2], dtype=np.int32)})
        assert len(chain.formulas) == 0

    def test_a_generated_template(self, chain):
        chain.formulas.add_formula("QI2", 7.0)
        template = FormulaTemplate("QI{a}", "{q} * T{a}")
        report = chain.formulas.add_generated_formulas(
            Origin.ORBITAL_LOADS,
            template,
            {"a": np.array([1, 2, 3], dtype=np.int32)},
            {"q": np.array([1.0, 2.0, 3.0])},
        )
        assert report.added == 2
        assert report.kept_user == 1
        assert report.failed == []
        chain.formulas.apply_formulas()
        assert chain.nodes.get_qi(1) == pytest.approx(300.0)
        assert chain.nodes.get_qi(2) == pytest.approx(7.0)
        assert chain.nodes.get_qi(3) == pytest.approx(3.0 * 320.0)
        assert chain.formulas.find("QI3").origin == Origin.ORBITAL_LOADS

    def test_move_formula(self, chain):
        formulas = chain.formulas
        formulas.add_formula("QI1", 1.0)
        formulas.add_formula("QI2", 2.0)
        formulas.add_formula("QI3", 3.0)

        assert formulas.move_formula("QI3", "QI1") is True
        assert formulas.move_formula_to_end(Entity.qi(chain.network, 1)) is True
        assert formulas.move_formula("QI4", "QI1") is False
        order = [f.entity.string_representation() for f in formulas.formulas]
        assert order == ["QI3", "QI2", "QI1"]
