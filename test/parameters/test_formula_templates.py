"""Formula templates, generated formulas and the list of a collection."""

import gc

import numpy as np
import pycanha_core as pcc
import pytest

par = pcc.parameters
Entity = par.Entity
FormulaKind = par.FormulaKind
FormulaTemplate = par.FormulaTemplate
GeneratedFormula = par.GeneratedFormula
NodeSlot = par.NodeSlot
NumberSlot = par.NumberSlot
Origin = par.Origin

NODES = 12
COUPLING = FormulaTemplate("GL({a},{b})", "{g} * k((T{a} + T{b}) / 2)")


@pytest.fixture
def model():
    """A chain of nodes with T = 10 n, and a table k(T) = 2 + T / 100."""
    tmm = pcc.tmm.ThermalMathematicalModel("templates")
    numbers = np.arange(1, NODES + 1)
    tmm.add_nodes(numbers, T=10.0 * numbers)
    tmm.add_conductive_couplings(
        numbers[:-1], numbers[1:], np.ones(NODES - 1), merge=pcc.tmm.CouplingMerge.NEW
    )
    tmm.parameters.add_parameter("p", 2.0)
    tmm.parameters.add_table("k", pcc.tmm.LookupTable1D(np.array([0.0, 1000.0]), np.array([2.0, 12.0])))
    return tmm


def slots(first, count):
    a = np.arange(first, first + count)
    return {
        "nodes": [NodeSlot("a", a), NodeSlot("b", a + 1)],
        "numbers": [NumberSlot("g", 0.5 * a)],
    }


def expected(node):
    return 0.5 * node * (2.0 + (10.0 * node + 5.0) / 100.0)


def order(formulas):
    return [formula.entity.string_representation() for formula in formulas]


class TestTemplates:
    def test_one_formula_per_slot_value(self, model):
        formulas = model.formulas
        formulas.add_formulas(COUPLING, **slots(1, 5))
        assert len(formulas) == 5
        formulas.apply_formulas()
        for node in range(1, 6):
            assert model.conductive_couplings.get_coupling_value(node, node + 1) == pytest.approx(
                expected(node)
            )
        formula = formulas.find("GL(2,3)")
        assert formula.origin == Origin.USER
        assert formula.kind == FormulaKind.ENTITIES
        assert formula.entity_dependencies == [
            model.entities.temperature(2),
            model.entities.temperature(3),
        ]
        assert formula.table_dependencies == ["k"]
        assert formula.expression == "1 * k((T2 + T3) / 2)"
        assert formula.get_value() == pytest.approx(expected(2))

    def test_a_slot_keeps_its_array_alive(self, model):
        def make():
            return NodeSlot("a", np.arange(1, 6)), NumberSlot("g", 0.5 * np.arange(1, 6))

        nodes, numbers = make()
        gc.collect()
        garbage = [np.full(5, 99) for _ in range(100)]
        np.testing.assert_array_equal(nodes.values, [1, 2, 3, 4, 5])
        assert not nodes.values.flags.writeable
        model.formulas.add_formulas(FormulaTemplate("QI{a}", "{g}"), [nodes], [numbers])
        model.formulas.apply_formulas()
        assert model.nodes.get_qi(3) == 1.5
        assert garbage

    def test_an_int64_array_is_read_in_place(self):
        numbers = np.arange(3)
        slot = NodeSlot("a", numbers)
        numbers[0] = 7
        assert slot.name == "a"
        assert slot.values[0] == 7
        # Other dtypes are converted once, exactly.
        np.testing.assert_array_equal(NodeSlot("a", np.array([1, 2], dtype=np.int16)).values, [1, 2])

    def test_only_node_slots(self, model):
        nodes = [NodeSlot("n", np.array([1, 2]))]
        model.formulas.add_formulas(FormulaTemplate("QI{n}", "T{n} * p"), nodes)
        model.formulas.apply_formulas()
        assert model.nodes.get_qi(2) == 40.0

    @pytest.mark.parametrize(
        ("template", "change"),
        [
            (COUPLING, {"nodes": [NodeSlot("a", np.arange(1, 4))]}),
            (COUPLING, {"numbers": [NumberSlot("a", np.ones(3))]}),
            (COUPLING, {"numbers": [NumberSlot("g", np.ones(1))]}),
            (COUPLING, {"numbers": [NumberSlot("g", np.ones(3)), NumberSlot("h", np.ones(3))]}),
            (FormulaTemplate("{a} + 1", "{g}"), {}),
        ],
        ids=["missing slot", "wrong kind", "other length", "unknown slot", "bad target"],
    )
    def test_a_malformed_call_adds_nothing(self, model, template, change):
        arguments = {**slots(1, 3), **change}
        with pytest.raises(ValueError):
            model.formulas.add_formulas(template, **arguments)
        with pytest.raises(ValueError):
            model.formulas.add_generated_formulas(Origin.CONDUCTION_BUILDER, template, **arguments)
        assert len(model.formulas) == 0

    def test_every_formula_is_checked_before_any_is_added(self, model):
        model.formulas.add_formula("GL(3,4)", 1.0)
        with pytest.raises(ValueError, match=r"GL\(3,4\)"):
            model.formulas.add_formulas(COUPLING, **slots(1, 4))
        twice = [NodeSlot("n", np.array([1, 1]))]
        with pytest.raises(ValueError):
            model.formulas.add_formulas(FormulaTemplate("QI{n}", "1"), twice)
        assert len(model.formulas) == 1

    def test_derivatives_per_formula(self, model):
        model.formulas.add_formulas(
            FormulaTemplate("QI{n}", "{g} * p**2"),
            [NodeSlot("n", np.array([1, 2]))],
            [NumberSlot("g", np.array([3.0, 4.0]))],
        )
        second = model.formulas.find("QI2")
        assert second.kind == FormulaKind.PARAMETERS
        second.calculate_derivatives()
        # d/dp (4 p^2) at p = 2.
        assert second.get_derivative_values() == pytest.approx([16.0])


class TestGeneratedFormulas:
    def generate(self, model, origin, entries):
        network = model.network
        return model.formulas.add_generated_formulas(
            origin, [GeneratedFormula(Entity.qi(network, n), text) for n, text in entries]
        )

    def test_origins_and_ranks(self):
        assert par.rank(Origin.USER) == par.OriginRank.USER
        assert par.rank(Origin.ETMS_READER) == par.OriginRank.FILE
        assert par.rank(Origin.RADIATIVE) == par.OriginRank.GENERATED
        assert par.OriginRank.GENERATED < par.OriginRank.FILE < par.OriginRank.USER
        assert str(Origin.CONDUCTION_BUILDER) == "conduction_builder"

    def test_a_user_formula_stays(self, model):
        model.formulas.add_formula("QI1", 5.0)
        report = self.generate(model, Origin.ETMS_READER, [(1, "7.0"), (2, "1.0")])
        assert (report.added, report.kept_formula, report.replaced) == (1, 1, 0)
        assert model.formulas.find("QI1").origin == Origin.USER
        assert model.formulas.find("QI2").origin == Origin.ETMS_READER

    def test_one_of_no_higher_rank_is_replaced_at_the_end(self, model):
        self.generate(model, Origin.CONDUCTION_BUILDER, [(1, "1.0"), (2, "2.0")])
        report = self.generate(model, Origin.ETMS_READER, [(1, "4.0")])
        assert report.replaced == 1
        assert order(model.formulas) == ["QI2", "QI1"]

    def test_a_refused_expression_is_reported(self, model):
        report = self.generate(model, Origin.ETMS_READER, [(1, "1 +"), (2, "QX7"), (3, "3.0")])
        assert report.added == 1
        assert [failed.target.string_representation() for failed in report.failed] == ["QI1", "QI2"]
        assert all(failed.message for failed in report.failed)

    def test_the_user_is_no_generator(self, model):
        with pytest.raises(ValueError):
            self.generate(model, Origin.USER, [(1, "1.0")])
        assert len(model.formulas) == 0

    def test_a_template_follows_the_rules_per_formula(self, model):
        formulas = model.formulas
        formulas.add_formula("GL(2,3)", 1.0)
        # The values of the couplings are the user's, so only the ones without
        # a stored value of a higher rank take a formula.
        report = formulas.add_generated_formulas(
            Origin.CONDUCTION_BUILDER, COUPLING, **slots(1, 3)
        )
        assert report.kept_formula == 1
        assert report.kept_value == 2
        assert report.added == 0
        assert "kept_value=2" in repr(report)

    def test_removing_an_origin(self, model):
        model.formulas.add_formula("QI1", 1.0)
        self.generate(model, Origin.CONDUCTION_BUILDER, [(2, "2.0"), (4, "4.0")])
        self.generate(model, Origin.ETMS_READER, [(3, "3.0")])
        assert model.formulas.remove_formulas(Origin.CONDUCTION_BUILDER) == 2
        assert order(model.formulas) == ["QI1", "QI3"]
        assert model.formulas.remove_formulas(Origin.CONDUCTION_BUILDER) == 0


class TestTheList:
    def test_contains_and_find(self, model):
        formulas = model.formulas
        formulas.add_formula("QI1", 1.0)
        entity = model.entities.internal_heat(1)
        assert formulas.contains("QI1") and formulas.contains(entity)
        assert "QI1" in formulas and entity in formulas
        assert "QI2" not in formulas
        assert formulas.find("QI2") is None
        assert formulas.find("not a target") is None
        assert formulas.find(entity) == formulas.find("QI1")

    def test_moving_a_formula_changes_when_it_runs(self, model):
        formulas = model.formulas
        formulas.add_formula("QI2", "QI1 + 1")
        formulas.add_formula("QI1", "5.0")
        formulas.add_formula("QI3", "QI1 * 2")
        formulas.apply_formulas()
        assert model.nodes.get_qi(2) == 1.0

        model.nodes.set_qi(1, 0.0)
        version = formulas.structure_version()
        assert formulas.move_formula("QI1", "QI2")
        assert formulas.structure_version() != version
        assert not formulas.is_compiled_current()
        assert order(formulas) == ["QI1", "QI2", "QI3"]
        formulas.apply_formulas()
        assert model.nodes.get_qi(2) == 6.0

        entities = model.entities
        assert formulas.move_formula_to_end("QI2")
        assert formulas.move_formula(entities.internal_heat(3), entities.internal_heat(1))
        assert order(formulas) == ["QI3", "QI1", "QI2"]
        assert formulas.move_formula_to_end(entities.internal_heat(3))
        assert order(formulas) == ["QI1", "QI2", "QI3"]
        assert not formulas.move_formula("QI4", "QI1")
        assert not formulas.move_formula_to_end("QI4")

    def test_iterating_builds_the_formulas_one_by_one(self, model):
        formulas = model.formulas
        formulas.add_formulas(COUPLING, **slots(1, 5))
        formulas.remove_formula("GL(2,3)")
        iterator = iter(formulas)
        first = next(iterator)
        assert type(first) is par.ExpressionFormula
        assert [f.entity.string_representation() for f in (first, *iterator)] == [
            "GL(1,2)",
            "GL(3,4)",
            "GL(4,5)",
            "GL(5,6)",
        ]
        assert order(formulas.formulas) == order(formulas)
        assert list(par.Formulas()) == []

    @pytest.mark.parametrize("change", ["add", "remove", "compile after a removal"])
    def test_a_change_during_the_iteration_is_an_error(self, model, change):
        formulas = model.formulas
        formulas.add_formulas(COUPLING, **slots(1, 5))
        formulas.apply_formulas()
        if change == "compile after a removal":
            formulas.remove_formula("GL(1,2)")
        iterator = iter(formulas)
        next(iterator)
        if change == "add":
            formulas.add_formula("QI1", 1.0)
        elif change == "remove":
            formulas.remove_formula("GL(3,4)")
        else:
            formulas.compile_formulas()
        with pytest.raises(RuntimeError, match="changed"):
            list(iterator)

    def test_formulas_outlive_the_iterator_and_the_model(self):
        def build():
            tmm = pcc.tmm.ThermalMathematicalModel("short_lived")
            tmm.add_node(1)
            tmm.nodes.set_T(1, 300.0)
            tmm.formulas.add_formula("QI1", "2 * T1")
            return next(iter(tmm.formulas)), tmm.formulas.find("QI1"), tmm.entity("T1")

        formula, found, entity = build()
        gc.collect()
        assert formula.get_value() == found.get_value() == 600.0
        assert entity.get_value() == 300.0

    def test_dependencies(self, model):
        formulas = model.formulas
        formulas.add_formulas(COUPLING, **slots(1, 3))
        formulas.add_formula("QI1", "p * T2")
        dependencies = formulas.dependencies()
        entities = model.entities
        assert dependencies.entities[entities.temperature(2)] == [
            entities.conductive_coupling(1, 2),
            entities.conductive_coupling(2, 3),
            entities.internal_heat(1),
        ]
        assert set(dependencies.parameters) == {"p"}
        assert len(dependencies.tables["k"]) == 3

    def test_inactive_formulas_leave_their_targets(self, model):
        formulas = model.formulas
        assert formulas.active is True
        formulas.add_formula("QI1", "p")
        formulas.active = False
        formulas.apply_formulas()
        assert model.nodes.get_qi(1) == 0.0
        formulas.active = True
        formulas.apply_formulas()
        assert model.nodes.get_qi(1) == 2.0


def test_equal_entities_are_one_dictionary_key(model):
    entities = model.entities
    table = {entities.temperature(1): "a", entities.conductive_coupling(1, 2): "b"}
    assert table[model.entity("T1")] == "a"
    assert table[model.entity("GL(2,1)")] == "b"
    assert model.entity("T2") not in table
