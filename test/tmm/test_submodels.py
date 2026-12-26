"""Submodels: nodes that share a number, told apart by a submodel id."""

import copy

import numpy as np
import pycanha_core as pcc
import pytest

tmm = pcc.tmm
Entity = pcc.parameters.Entity
EntityType = pcc.parameters.EntityType
ROOT = tmm.ROOT_SUBMODEL
BOUNDARY = tmm.NodeType.BOUNDARY
DIFFUSIVE = tmm.NodeType.DIFFUSIVE

QUANTITIES = ["T", "C", "qs", "qa", "qe", "qi", "qr", "a", "fx", "fy", "fz", "eps", "aph"]


@pytest.fixture
def model():
    """Nodes 1..4 in ROOT, "panel" and "radiator", at 1..4, 11..14 and 21..24 K.

    GL(n, n + 1) = 1 inside each, GL(panel:1, radiator:1) = 2.
    """
    model = tmm.ThermalMathematicalModel("submodels")
    panel = model.add_submodel("panel")
    radiator = model.add_submodel("radiator")
    numbers = np.arange(1, 5)
    for part, submodel in enumerate((ROOT, panel, radiator)):
        model.add_nodes(numbers, T=10.0 * part + numbers, submodel=submodel)
        model.add_conductive_couplings(
            numbers[:-1], numbers[1:], np.ones(3), submodel_1=submodel, submodel_2=submodel
        )
    model.add_conductive_coupling(1, 1, 2.0, submodel_1=panel, submodel_2=radiator)
    return model


@pytest.fixture
def panel(model):
    return model.submodel_id("panel")


@pytest.fixture
def radiator(model):
    return model.submodel_id("radiator")


class TestRegistry:
    def test_names_and_ids(self):
        model = tmm.ThermalMathematicalModel("registry")
        assert ROOT == 0
        assert model.add_submodel("Panel") == 1
        assert model.nodes.add_submodel("box_2") == 2
        assert model.submodel_ids() == [0, 1, 2]
        assert model.submodel_id("PANEL") == 1
        assert model.submodel_id("root") == 0
        assert model.submodel_id("wing") is None
        assert model.submodel_name(1) == "panel"
        model.rename_submodel(1, "skin")
        assert model.nodes.submodel_name(1) == "skin"
        model.remove_submodel(1)
        # Ids are never reused.
        assert model.add_submodel("panel") == 3
        assert model.submodel_ids() == [0, 2, 3]

    @pytest.mark.parametrize("name", ["root", "ROOT", "box", "2box", "a:b", "a b", ""])
    def test_refused_names(self, name):
        nodes = tmm.Nodes()
        nodes.add_submodel("box")
        with pytest.raises(ValueError):
            nodes.add_submodel(name)

    def test_refused_ids(self):
        nodes = tmm.Nodes()
        with pytest.raises(ValueError):
            nodes.rename_submodel(0, "other")
        with pytest.raises(ValueError):
            nodes.remove_submodel(0)
        with pytest.raises(ValueError):
            nodes.submodel_name(4)
        with pytest.raises(TypeError):
            nodes.submodel_name(-1)
        with pytest.raises(TypeError):
            nodes.submodel_name(70_000)

    def test_the_registry_is_a_copy(self, model, panel):
        registry = model.nodes.submodels()
        assert registry.ids() == [0, 1, 2]
        assert registry.size() == registry.id_bound() == 3
        assert registry.find("Radiator") == 2
        registry.remove(panel)
        assert not registry.contains(panel)
        assert model.submodel_name(panel) == "panel"
        assert tmm.SubmodelRegistry.normalize("Wing_1") == "wing_1"
        assert tmm.SubmodelRegistry.normalize("1wing") is None
        assert registry.add("wing") == 3
        registry.rename(3, "flap")
        assert registry.name(3) == "flap"

    def test_node_keys(self):
        assert tmm.node_key_make(5, 0) == 5
        key = tmm.node_key_make(-7, 3)
        assert key == 3 * tmm.node_key_submodel_base - 7 + tmm.node_key_number_bias
        assert (tmm.node_key_submodel(key), tmm.node_key_number(key)) == (3, -7)
        assert tmm.node_key_in_submodel(key) and not tmm.node_key_in_submodel(5)
        low, high = tmm.node_key_range(3)
        assert low <= key < high
        assert tmm.node_key_number_bits == 48
        assert tmm.MAX_SUBMODEL_ID == 32767

    def test_the_range_of_the_node_numbers(self):
        assert tmm.MAX_NODE_NUM == -tmm.MIN_NODE_NUM == 2**47 - 1
        assert tmm.is_valid_node_num(tmm.MAX_NODE_NUM)
        assert not tmm.is_valid_node_num(tmm.MAX_NODE_NUM + 1)
        assert tmm.MAX_NUM_NODES == 2**31 - 1


class TestNodes:
    @pytest.mark.parametrize("quantity", QUANTITIES)
    def test_every_quantity(self, model, panel, radiator, quantity):
        nodes = model.nodes
        getter = getattr(nodes, f"get_{quantity}")
        setter = getattr(nodes, f"set_{quantity}")
        pointer = getattr(nodes, f"get_{quantity}_value_pointer")
        root, other = getter(2), getter(2, submodel=radiator)
        assert setter(2, 0.25, submodel=panel) is True
        assert getter(2, submodel=panel) == 0.25
        assert (getter(2), getter(2, submodel=radiator)) == (root, other)
        assert setter(2, 0.75, submodel=ROOT) is True
        assert getter(2) == getter(2, submodel=ROOT) == 0.75
        assert pointer(2, submodel=panel) not in (0, pointer(2), pointer(2, submodel=radiator))
        # Nothing at an unknown submodel.
        assert np.isnan(getter(2, submodel=9))
        assert setter(2, 1.0, submodel=9) is False
        assert pointer(2, submodel=9) == 0

    def test_a_submodel_in_the_place_of_a_value_is_an_error(self, model, panel):
        nodes = model.nodes
        with pytest.raises(TypeError):
            nodes.set_qi(2, panel, 2.0)
        with pytest.raises(TypeError):
            nodes.get_T(2, panel)
        with pytest.raises(TypeError):
            nodes.set_type(2, panel, BOUNDARY)
        with pytest.raises(TypeError):
            nodes.get_T(2, submodel="panel")

    def test_identity(self, model, panel, radiator):
        nodes = model.nodes
        assert nodes.has_submodel_nodes()
        assert not tmm.Nodes().has_submodel_nodes()
        idx = nodes.get_idx_from_node_num(3, submodel=panel)
        assert idx == 6  # after the four ROOT nodes and panel's 1 and 2
        assert nodes.get_node_num_sm_from_idx(idx) == (3, panel)
        assert nodes.get_node_num_sm_from_idx(99) is None
        assert nodes.node_label_from_idx(idx) == "panel:3"
        assert nodes.node_label_from_idx(2) == "3"
        assert nodes.node_label(8, submodel=radiator) == "radiator:8"
        assert nodes.is_node(3, submodel=radiator)
        assert not nodes.is_node(8, submodel=radiator)
        assert nodes.get_idx_from_node_num(8, submodel=radiator) is None
        node = nodes.get_node_from_node_num(3, submodel=panel)
        assert (node.node_num, node.submodel, node.T) == (3, panel, 13.0)
        assert tmm.Node(3).submodel == ROOT

        numbers, submodels = nodes.node_numbers_sm()
        assert (numbers.dtype, submodels.dtype) == (np.int64, np.uint16)
        np.testing.assert_array_equal(numbers, [1, 2, 3, 4] * 3)
        np.testing.assert_array_equal(submodels, np.repeat([0, 1, 2], 4))
        np.testing.assert_array_equal(
            nodes.node_keys(),
            [tmm.node_key_make(int(n), int(s)) for n, s in zip(numbers, submodels, strict=True)],
        )

    def test_numbers_alone_are_refused(self, model, panel):
        with pytest.raises(RuntimeError, match="node_numbers_sm"):
            model.nodes.node_numbers()
        with pytest.raises(RuntimeError, match="get_node_num_sm_from_idx"):
            model.nodes.get_node_num_from_idx(6)
        assert model.nodes.get_node_num_from_idx(2) == 3

    def test_adding_and_removing(self, model, panel):
        node = tmm.Node(7)
        node.T = 70.0
        model.add_node(node, submodel=panel)
        model.add_node(8, submodel=panel)
        model.network.add_node(tmm.Node(9), submodel=panel)
        model.nodes.add_node(tmm.Node(10), submodel=panel)
        assert model.nodes.get_T(7, submodel=panel) == 70.0
        for number in (7, 8, 9, 10):
            assert model.nodes.is_node(number, submodel=panel)
            assert not model.nodes.is_node(number)
        model.network.remove_node(9, submodel=panel)
        model.nodes.remove_node(10, submodel=panel)
        assert not model.nodes.is_node(9, submodel=panel)
        assert not model.nodes.is_node(10, submodel=panel)
        # An unknown submodel takes no node.
        model.add_node(11, submodel=9)
        assert model.nodes.num_nodes == 14

    def test_types(self, model, panel, radiator):
        nodes = model.nodes
        assert nodes.set_type(4, BOUNDARY, submodel=panel)
        assert nodes.get_type(4, submodel=panel) == BOUNDARY
        assert nodes.get_type(4) == nodes.get_type(4, submodel=radiator) == DIFFUSIVE
        # The couplings follow their nodes.
        assert (
            model.conductive_couplings.get_coupling_value(3, 4, submodel_1=panel, submodel_2=panel)
            == 1.0
        )

    def test_removing_a_submodel(self, model, panel, radiator):
        model.remove_submodel(panel)
        assert model.nodes.num_nodes == 8
        assert model.nodes.get_T(4, submodel=radiator) == 24.0
        *_, values, submodel_1, submodel_2 = model.conductive_couplings.to_arrays_sm()
        np.testing.assert_array_equal(values, np.ones(6))
        assert set(submodel_1) | set(submodel_2) == {ROOT, radiator}


class TestBulkNodes:
    def test_one_submodel_or_one_per_node(self):
        model = tmm.ThermalMathematicalModel("bulk")
        a, b = model.add_submodel("a"), model.add_submodel("b")
        assert model.add_nodes(np.array([1, 2]), T=np.array([1.0, 2.0]), submodel=a).accepted == 2
        ids = np.array([a, b, ROOT, 9])
        report = model.nodes.add_nodes(
            np.array([3, 3, 3, 3]), T=np.array([3.0, 4.0, 5.0, 6.0]), submodel=ids
        )
        assert (report.accepted, report.rejected) == (3, 1)
        assert "9" in report.first_rejections[0]
        assert [model.nodes.get_T(3, submodel=s) for s in (a, b, ROOT)] == [3.0, 4.0, 5.0]
        assert model.network.add_nodes(np.array([4]), submodel=b).accepted == 1

    @pytest.mark.parametrize("dtype", [np.uint16, np.int64, np.int32, np.uint8])
    def test_any_integer_dtype(self, model, dtype):
        ids = np.array([0, 1, 2], dtype=dtype)
        read = model.nodes.get_values(
            tmm.NodeAttribute.T, np.array([1, 1, 1], dtype=np.int32), submodel=ids
        )
        np.testing.assert_array_equal(read, [1.0, 11.0, 21.0])

    @pytest.mark.parametrize("wide", [2**16 + 1, -1])
    def test_an_id_that_does_not_fit_is_never_wrapped(self, model, wide):
        with pytest.raises(ValueError, match=str(wide)):
            model.nodes.get_values(
                tmm.NodeAttribute.T, np.array([1, 2]), submodel=np.array([wide, 1])
            )
        with pytest.raises(ValueError, match=str(wide)):
            model.nodes.get_values(
                tmm.NodeAttribute.T,
                np.array([1, 2], dtype=np.int32),
                submodel=np.array([wide, 1], dtype=np.int32),
            )

    def test_values(self, model, panel, radiator):
        nodes = model.nodes
        qi = tmm.NodeAttribute.QI
        numbers = np.array([1, 2])
        assert nodes.set_values(qi, numbers, np.array([5.0, 6.0]), submodel=panel).accepted == 2
        mixed = np.array([radiator, ROOT])
        assert nodes.set_values(qi, numbers, np.array([7.0, 8.0]), submodel=mixed).accepted == 2
        np.testing.assert_array_equal(nodes.get_values(qi, numbers, submodel=panel), [5.0, 6.0])
        np.testing.assert_array_equal(nodes.get_values(qi, numbers, submodel=mixed), [7.0, 8.0])
        np.testing.assert_array_equal(nodes.get_values(qi, numbers), [0.0, 8.0])
        # Every node, in internal order.
        np.testing.assert_array_equal(
            nodes.get_values(qi), [0.0, 8.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0]
        )
        with pytest.raises(ValueError):
            nodes.get_values(qi, submodel=panel)
        assert nodes.set_values(qi, numbers, np.ones(2), submodel=np.array([1])).accepted == 0

    @pytest.mark.parametrize("form", [list, np.asarray])
    def test_types(self, model, panel, radiator, form):
        nodes = model.nodes
        assert nodes.set_types(form([3, 4]), BOUNDARY, submodel=panel).accepted == 2
        assert (
            nodes.set_types(form([4, 4]), BOUNDARY, submodel=np.array([ROOT, radiator])).accepted
            == 2
        )
        assert nodes.num_bound_nodes == 4
        assert nodes.get_type(3, submodel=panel) == BOUNDARY
        assert nodes.get_type(3) == DIFFUSIVE


class TestCouplings:
    @pytest.mark.parametrize("name", ["conductive_couplings", "radiative_couplings"])
    def test_one_coupling(self, model, panel, radiator, name):
        couplings = getattr(model, name)
        pair = {"submodel_1": panel, "submodel_2": ROOT}
        couplings.add_coupling(2, 3, 0.5, **pair)
        assert couplings.get_coupling_value(2, 3, **pair) == 0.5
        assert couplings.get_coupling_value(3, 2, submodel_1=ROOT, submodel_2=panel) == 0.5
        couplings.set_coupling_value(2, 3, 0.75, **pair)
        assert couplings.get_coupling_value(2, 3, **pair) == 0.75
        assert couplings.get_coupling_value_pointer(2, 3, **pair) != 0
        assert couplings.get_coupling_value(2, 3, submodel_1=ROOT, submodel_2=radiator) == 0.0
        assert np.isnan(couplings.get_coupling_value(2, 3, submodel_1=9, submodel_2=ROOT))

    def test_both_submodels_are_needed(self, model, panel):
        couplings = model.conductive_couplings
        with pytest.raises(TypeError):
            couplings.get_coupling_value(1, 2, submodel_1=panel)
        with pytest.raises(TypeError):
            couplings.add_coupling(1, 3, 1.0, submodel_2=panel)
        with pytest.raises(TypeError):
            couplings.get_coupling_value(1, 2, panel, panel)
        with pytest.raises(TypeError):
            model.add_conductive_coupling(1, 3, 1.0, submodel_1=panel)
        with pytest.raises(TypeError):
            model.flow_conductive(1, 2, submodel_1=panel)
        with pytest.raises(TypeError):
            couplings.add_couplings(np.array([1]), np.array([3]), np.ones(1), submodel_1=panel)
        with pytest.raises(TypeError):
            couplings.get_values(np.array([1]), np.array([2]), submodel_2=panel)
        with pytest.raises(TypeError):
            model.entities.conductive_coupling(1, 2, submodel_1=panel)

    def test_the_generic_container(self, model, panel, radiator):
        nodes = tmm.Nodes()
        a, b = nodes.add_submodel("a"), nodes.add_submodel("b")
        nodes.add_nodes(np.array([1, 1]), submodel=np.array([a, b]))
        couplings = tmm.Couplings(nodes)
        ends = {"submodel_1": a, "submodel_2": b}
        assert not couplings.coupling_exists(1, 1, **ends)
        couplings.add_new_coupling(1, 1, 1.0, **ends)
        couplings.add_new_coupling(1, 1, 9.0, **ends)
        assert couplings.get_coupling_value(1, 1, **ends) == 1.0
        couplings.add_sum_coupling(1, 1, 2.0, **ends)
        couplings.add_sum_coupling_verbose(1, 1, 3.0, **ends)
        assert couplings.get_coupling_value(1, 1, **ends) == 6.0
        couplings.add_ovw_coupling(1, 1, 4.0, **ends)
        couplings.add_ovw_coupling_verbose(1, 1, 5.0, **ends)
        assert couplings.get_coupling_value(1, 1, **ends) == 5.0
        assert couplings.coupling_exists(1, 1, **ends)
        assert couplings.get_coupling_value_address(1, 1, **ends) != 0
        with pytest.raises(RuntimeError, match="get_coupling_sm_from_coupling_idx"):
            couplings.get_coupling_from_coupling_idx(0)
        found = couplings.get_coupling_sm_from_coupling_idx(0)
        assert (found.node_1, found.node_2, found.value) == (1, 1, 5.0)
        assert (found.submodel_1, found.submodel_2) == (a, b)
        assert couplings.get_coupling_sm_from_coupling_idx(7) is None
        made = tmm.CouplingSm(1, 2, 3.0, submodel_1=a, submodel_2=b)
        assert (made.node_2, made.submodel_2) == (2, b)

    @pytest.mark.parametrize("dtype", [np.int64, np.int32])
    def test_bulk(self, model, panel, radiator, dtype):
        node_1, node_2 = np.array([1, 2], dtype=dtype), np.array([3, 4], dtype=dtype)
        radiative = model.radiative_couplings
        ends = {"submodel_1": panel, "submodel_2": np.array([ROOT, radiator])}
        report = model.add_radiative_couplings(node_1, node_2, np.array([0.1, 0.2]), **ends)
        assert report.accepted == 2
        np.testing.assert_array_equal(radiative.get_values(node_1, node_2, **ends), [0.1, 0.2])
        assert radiative.set_values(node_1, node_2, np.array([0.3, 0.4]), **ends).accepted == 2
        assert (
            radiative.get_coupling_value(2, 4, submodel_1=panel, submodel_2=radiator) == 0.4
        )
        report = radiative.add_couplings(
            node_1, node_2, np.ones(2), tmm.CouplingMerge.SUM, submodel_1=panel, submodel_2=9
        )
        assert report.rejected == 2
        first, second, values, submodel_1, submodel_2 = radiative.to_arrays_sm()
        assert submodel_1.dtype == submodel_2.dtype == np.uint16
        stored = {
            (int(n1), int(s1), int(n2), int(s2)): float(v)
            for n1, n2, v, s1, s2 in zip(
                first, second, values, submodel_1, submodel_2, strict=True
            )
        }
        assert stored == {(3, ROOT, 1, panel): 0.3, (2, panel, 4, radiator): 0.4}
        with pytest.raises(RuntimeError, match="to_arrays_sm"):
            radiative.to_arrays()

    def test_an_array_of_another_length_rejects_the_call(self, model, panel):
        report = model.add_conductive_couplings(
            np.array([1, 2]),
            np.array([3, 4]),
            np.ones(2),
            submodel_1=np.array([panel]),
            submodel_2=ROOT,
        )
        assert report.accepted == 0
        assert report.rejected == 2

    def test_flows(self, model, panel, radiator):
        ends = {"submodel_1": panel, "submodel_2": radiator}
        # GL (T2 - T1), into the first node: 2 (21 - 11).
        assert model.flow_conductive(1, 1, **ends) == pytest.approx(20.0)
        assert model.network.flow_conductive([1, 2], [1, 2], **ends) == pytest.approx(20.0)
        assert model.flow_conductive(1, 2) == pytest.approx(1.0)
        model.add_radiative_coupling(1, 1, 0.5, **ends)
        expected = 5.670374419e-8 * 0.5 * (21.0**4 - 11.0**4)
        assert model.flow_radiative(1, 1, **ends) == pytest.approx(expected)
        assert model.flow_radiative([1], [1], **ends) == pytest.approx(expected)


class TestEntitiesAndFormulas:
    def test_text_round_trip(self, model, panel):
        for text in ["T:panel:3", "QS:radiator:2", "GL(panel:1,radiator:1)", "GR(2,panel:3)", "T3"]:
            entity = model.entity(text)
            assert entity.string_representation() == text
        spaced = model.entity(" t : PANEL : 3 ")
        assert spaced == Entity.t(model.network, 3, submodel=panel)
        assert spaced == model.entities.temperature(3, submodel=panel)
        assert spaced.get_value() == 13.0
        assert (spaced.node_1, spaced.submodel_1) == (3, panel)
        assert spaced.key_1 == tmm.node_key_make(3, panel)
        assert spaced.network is model.network
        assert model.find_entity("T:wing:3") is None
        assert model.entity("T3") != spaced
        assert hash(model.entity("T:panel:3")) == hash(spaced)

    @pytest.mark.parametrize("name", ["t", "c", "qs", "qa", "qe", "qi", "qr"])
    def test_one_node_factories(self, model, panel, name):
        entity = getattr(Entity, name)(model.network, 2, submodel=panel)
        assert entity.string_representation() == f"{name.upper()}:panel:2"
        assert model.entities.attribute(name.upper(), 2, submodel=panel) == entity
        assert entity.set_value(7.0)
        getter = name.upper() if name in "tc" else name
        assert getattr(model.nodes, f"get_{getter}")(2, submodel=panel) == 7.0

    def test_the_helper(self, model, panel, radiator):
        entities = model.entities
        for name, token in {
            "temperature": "T",
            "capacity": "C",
            "solar_heat": "QS",
            "albedo_heat": "QA",
            "earth_ir": "QE",
            "internal_heat": "QI",
            "other_heat": "QR",
        }.items():
            entity = getattr(entities, name)(2, submodel=radiator)
            assert entity.string_representation() == f"{token}:radiator:2"
        ends = {"submodel_1": radiator, "submodel_2": panel}
        coupling = entities.conductive_coupling(1, 1, **ends)
        assert coupling == Entity.gl(model.network, 1, 1, **ends)
        # Ordered by key: panel comes first.
        assert (coupling.submodel_1, coupling.submodel_2) == (panel, radiator)
        assert coupling.get_value() == 2.0
        assert entities.radiative_coupling(1, 1, **ends) == Entity.gr(model.network, 1, 1, **ends)

    def test_make_and_from_keys(self, model, panel):
        made = Entity.make(model.network, EntityType.T, 3, submodel_1=panel, submodel_2=ROOT)
        assert made.string_representation() == "T:panel:3"
        key = tmm.node_key_make(3, panel)
        assert Entity.from_keys(model.network, EntityType.T, key) == made
        for entity in (made, model.entity("GL(panel:1,radiator:1)"), model.entity("T3")):
            symbol = entity.internal_symbol_name()
            assert Entity.from_internal_symbol(model.network, symbol) == entity

    def test_formulas(self, model, panel, radiator):
        model.parameters.add_parameter("p", 3.0)
        formulas = model.formulas
        formulas.add_formula("QI:panel:1", "p * T:radiator:2 + T2")
        formulas.add_formula(model.entities.internal_heat(1), "T:panel:1")
        formulas.apply_formulas()
        assert model.nodes.get_qi(1, submodel=panel) == pytest.approx(3.0 * 22.0 + 2.0)
        assert model.nodes.get_qi(1) == 11.0
        assert formulas.find("QI:panel:1").expression == "p * T:radiator:2 + T2"
        # A new name changes the text, not the formula.
        model.rename_submodel(radiator, "wing")
        assert formulas.is_compiled_current()
        assert formulas.find("QI:panel:1").expression == "p * T:wing:2 + T2"
        with pytest.raises(ValueError):
            formulas.add_formula("QI2", "T:nowhere:1")
        model.remove_submodel(radiator)
        with pytest.raises(RuntimeError):
            formulas.apply_formulas()

    def test_a_template_with_submodels(self, model, panel, radiator):
        par = pcc.parameters
        nodes = [
            par.NodeSlot("a", np.array([1, 2, 3]), submodels=panel),
            par.NodeSlot("b", np.array([2, 3, 4]), submodels=np.array([panel, radiator, ROOT])),
        ]
        assert nodes[0].submodels == panel
        np.testing.assert_array_equal(nodes[1].submodels, [panel, radiator, ROOT])
        assert par.NodeSlot("c", np.array([1])).submodels == ROOT
        numbers = [par.NumberSlot("g", np.array([1.0, 2.0, 3.0]))]
        template = par.FormulaTemplate("QI{a}", "{g} * T{b}")
        model.formulas.add_formulas(template, nodes, numbers)
        model.formulas.apply_formulas()
        np.testing.assert_allclose(
            model.nodes.get_values(tmm.NodeAttribute.QI, np.array([1, 2, 3]), submodel=panel),
            [1.0 * 12.0, 2.0 * 23.0, 3.0 * 4.0],
        )
        assert model.nodes.get_qi(1) == 0.0
        with pytest.raises(ValueError):
            par.NodeSlot("a", np.array([1, 2]), submodels=np.array([panel]))
        with pytest.raises(TypeError):
            par.NodeSlot("a", np.array([1, 2]), panel)


class TestFlatten:
    def test_default_numbers_and_back(self, model, panel, radiator):
        model.formulas.add_formula("QI:panel:1", "2 * T:radiator:2")
        keys = model.nodes.node_keys()
        mapping = model.flatten()
        # One digit: panel is 10 + n, radiator 20 + n.
        np.testing.assert_array_equal(mapping.numbers, [11, 12, 13, 14, 21, 22, 23, 24])
        assert mapping.numbers.dtype == mapping.keys.dtype == np.int64
        assert mapping.keys[0] == tmm.node_key_make(1, panel)
        assert not model.nodes.has_submodel_nodes()
        assert model.nodes.get_T(23) == 23.0
        assert model.conductive_couplings.get_coupling_value(11, 21) == 2.0
        assert model.formulas.find("QI11").expression == "2 * T22"
        assert model.submodel_id("panel") == panel

        # A mapping saved as arrays gives the same nodes back.
        saved = tmm.FlattenMapping(mapping.numbers.copy(), mapping.keys.copy())
        model.unflatten(saved)
        np.testing.assert_array_equal(model.nodes.node_keys(), keys)
        assert model.formulas.find("QI:panel:1").expression == "2 * T:radiator:2"

    def test_explicit_offsets(self, model, panel, radiator):
        mapping = model.flatten([radiator, panel], [500, 7000])
        np.testing.assert_array_equal(mapping.numbers[[0, -1]], [501, 7004])
        assert model.nodes.get_T(7001) == 11.0

    @pytest.mark.parametrize(
        ("submodels", "offsets"),
        [
            ([1], [5000]),  # radiator has nodes and no offset
            ([1, 2], [5000, 5000]),  # two nodes on one number
            ([1, 2], [0, 5000]),  # over the ROOT nodes
            ([1, 2], [2**47, 0]),  # outside the range
            ([0, 1, 2], [0, 100, 200]),  # ROOT
            ([1, 2], [5000]),  # other length
        ],
    )
    def test_refusals_change_nothing(self, model, submodels, offsets):
        keys = model.nodes.node_keys()
        with pytest.raises(ValueError):
            model.flatten(submodels, offsets)
        np.testing.assert_array_equal(model.nodes.node_keys(), keys)

    def test_an_unsorted_mapping_is_refused(self, model):
        mapping = model.flatten()
        with pytest.raises(ValueError):
            model.unflatten(tmm.FlattenMapping(mapping.numbers[::-1], mapping.keys))
        assert not model.nodes.has_submodel_nodes()

    def test_a_flattened_copy(self, model, panel):
        keys = model.nodes.node_keys()
        flat, mapping = model.flattened()
        assert type(flat) is tmm.ThermalMathematicalModel
        assert flat.name == "submodels_copy"
        assert flat.nodes.get_T(12) == 12.0
        np.testing.assert_array_equal(model.nodes.node_keys(), keys)
        flat.unflatten(mapping)
        np.testing.assert_array_equal(flat.nodes.node_keys(), keys)
        other, _ = model.flattened([1, 2], [100, 200], new_name="other")
        assert other.name == "other"
        assert other.nodes.get_T(204) == 24.0
        with pytest.raises(ValueError):
            model.flattened([1, 2], [0, 0])

    def test_a_flat_model_solves_to_the_same_temperatures(self):
        def build():
            model = tmm.ThermalMathematicalModel("solve")
            panel = model.add_submodel("panel")
            model.add_nodes(np.array([1, 2]), qi=np.array([1.0, 2.0]))
            model.add_nodes(np.array([1]), type=BOUNDARY, T=np.array([10.0]), submodel=panel)
            model.add_conductive_coupling(1, 2, 0.5)
            model.add_conductive_coupling(2, 1, 0.25, submodel_1=ROOT, submodel_2=panel)
            return model

        def solve(model):
            solver = pcc.solvers.steady.SteadyState(model)
            solver.initialize()
            solver.solve()
            assert solver.converged
            return model.nodes.get_T(1), model.nodes.get_T(2)

        expected = (10.0 + 3.0 / 0.25 + 1.0 / 0.5, 10.0 + 3.0 / 0.25)
        model = build()
        assert solve(model) == pytest.approx(expected)
        flat, _ = build().flattened()
        assert solve(flat) == pytest.approx(expected)


class TestCopy:
    def test_the_copy_is_independent(self, model, panel):
        model.parameters.add_parameter("p", 2.0)
        model.formulas.add_formula("QI1", "p")
        model.time = 5.0
        other = model.copy()
        assert (other.name, other.time) == ("submodels_copy", 5.0)
        assert model.copy("named").name == "named"
        np.testing.assert_array_equal(other.nodes.node_keys(), model.nodes.node_keys())
        other.nodes.set_T(1, 99.0)
        other.parameters.set_parameter("p", 7.0)
        other.rename_submodel(panel, "skin")
        other.formulas.apply_formulas()
        assert (other.nodes.get_qi(1), model.nodes.get_qi(1)) == (7.0, 0.0)
        assert model.nodes.get_T(1) == 1.0
        assert model.submodel_name(panel) == "panel"

    def test_callable_formulas_are_left_out(self, model):
        model.formulas.add_callable_formula("QI1", lambda: 1.0)
        model.formulas.add_formula("QI2", 2.0)
        assert [f.entity.string_representation() for f in model.copy().formulas] == ["QI2"]

    def test_thermal_data_only_when_asked(self, model):
        model.thermal_data.models.add_model("run", tmm.DataModel([1, 2]))
        assert model.copy().thermal_data.models.model_names == []
        assert model.copy(with_thermal_data=True).thermal_data.models.model_names == ["run"]

    def test_a_thermal_model_copies_its_geometry(self):
        gmm = pcc.gmm
        model = tmm.ThermalModel("tm")
        material = gmm.BulkMaterial("alu", 2700.0, 160.0, 900.0)
        for name, start in (("a", 1), ("b", 11)):
            mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
            mesh.side1_material = material
            mesh.side1_thick = 0.002
            mesh.node1_start, mesh.node1_step = start, 1
            mesh.conductive_active_side = gmm.ActiveSide.SIDE1
            plate = gmm.Rectangle(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
            model.gmm.add(gmm.GeometryItem(name, plate, mesh))
        model.build_tmm_from_gmm()
        panel = model.tmm.add_submodel("panel")
        model.tmm.add_node(1, submodel=panel)

        other = model.copy("other")
        assert type(other) is tmm.ThermalModel
        assert other.name == "other"
        items = [other.gmm.get_item(name) for name in ("a", "b")]
        copied = [item.thermal_mesh.side1_material for item in items]
        assert copied[0] is copied[1] or copied[0].density == copied[1].density
        assert items[0] is not model.gmm.get_item("a")
        copied[0].density = 1.0
        assert material.density == 2700.0
        assert other.build_tmm_from_gmm().nodes_created == 4

        flat, mapping = model.flattened()
        # The largest number is 12, two digits.
        np.testing.assert_array_equal(mapping.numbers, [101])
        assert flat.tmm.nodes.is_node(101)
        assert flat.gmm.get_item("b") is not None
        mapping = model.flatten()
        assert model.tmm.nodes.is_node(101)
        model.unflatten(mapping)
        assert model.tmm.nodes.is_node(1, submodel=panel)

    @pytest.mark.parametrize("make", [tmm.ThermalMathematicalModel, tmm.ThermalModel])
    @pytest.mark.parametrize("function", [copy.copy, copy.deepcopy])
    def test_the_copy_module_is_refused(self, make, function):
        with pytest.raises(TypeError):
            function(make("model"))


class TestOutput:
    @pytest.fixture
    def solved(self, model, panel):
        model.nodes.set_types([4], BOUNDARY)
        model.nodes.set_values(tmm.NodeAttribute.C, np.array([1, 2, 3]), np.full(3, 5.0))
        for submodel in (1, 2):
            model.nodes.set_values(
                tmm.NodeAttribute.C, np.arange(1, 5), np.full(4, 5.0), submodel=submodel
            )
        model.add_conductive_coupling(4, 4, 1.0, submodel_1=ROOT, submodel_2=panel)
        solver = pcc.solvers.transient.CrankNicolson(model)
        solver.set_simulation_time(0.0, 3.0, 0.5, 1.0)
        solver.output_attributes = {pcc.DataModelAttribute.T, pcc.DataModelAttribute.KL}
        solver.initialize()
        solver.solve()
        return model, solver.output_model

    def test_the_labels(self, solved, panel):
        model, output = solved
        assert output.node_numbers == [1, 2, 3, *[1, 2, 3, 4] * 2, 4]
        assert output.node_submodels.dtype == np.uint16
        np.testing.assert_array_equal(output.node_submodels, [0] * 3 + [1] * 4 + [2] * 4 + [0])
        names = np.asarray(output.submodel_names)[output.node_submodels]
        assert list(names[[0, 3, 7]]) == ["root", "panel", "radiator"]
        model.rename_submodel(panel, "skin")
        assert output.submodel_names == ["root", "panel", "radiator"]

    def test_the_flows(self, solved, panel, radiator):
        model, output = solved
        ends = {"submodel_1": panel, "submodel_2": radiator}
        # The model holds the last stored temperatures.
        expected = model.flow_conductive(1, 1, **ends)
        assert output.flow_conductive(1, 1, 3.0, **ends)[0, 1] == pytest.approx(expected)
        history = output.flow_conductive([1, 2], [1], 0.0, 3.0, **ends)
        assert history.shape == (4, 2)
        assert history[-1, 1] == pytest.approx(model.flow_conductive([1, 2], [1], **ends))
        assert output.flow_conductive(1, 1, **ends)[0, 1] == pytest.approx(20.0)
        assert output.flow_conductive(1, 2, 3.0)[0, 1] == pytest.approx(model.flow_conductive(1, 2))
        with pytest.raises(ValueError):
            output.flow_conductive(1, 1, submodel_1=9, submodel_2=panel)
        with pytest.raises(TypeError):
            output.flow_conductive(1, 1, submodel_1=panel)

    def test_labels_given_by_hand(self):
        data = tmm.DataModel([1, 1], [0, 2], ["root", "", "panel"])
        assert data.submodel_names == ["root", "", "panel"]
        with pytest.raises(ValueError):
            data.set_node_numbers([1, 2], [0], ["root"])
        with pytest.raises(ValueError):
            tmm.DataModel([1], [1], ["root", ""])
        np.testing.assert_array_equal(data.node_submodels, [0, 2])
        data.set_node_numbers([5])
        assert (data.node_numbers, data.submodel_names) == ([5], ["root"])
        data.node_numbers = [6, 7]
        np.testing.assert_array_equal(data.node_submodels, [0, 0])

    def test_a_non_converged_node_is_named(self):
        model = tmm.ThermalMathematicalModel("unconverged")
        panel = model.add_submodel("panel")
        model.add_nodes(np.array([5]), T=np.array([250.0]), qi=np.array([2.0]), submodel=panel)
        model.add_nodes(np.array([3]), type=BOUNDARY, T=np.array([3.0]))
        model.add_radiative_coupling(5, 3, 1.0, submodel_1=panel, submodel_2=ROOT)
        solver = pcc.solvers.steady.SteadyState(model)
        solver.max_iterations = 1
        solver.tolerance = 1e-12
        solver.initialize()
        solver.solve()
        report = solver.report()
        (step,) = report.nonconverged
        assert (step.node, step.submodel, step.submodel_name) == (5, panel, "panel")
        assert "panel:5" in str(report)
        assert report.to_dict()["nonconverged.submodel"] == ["panel"]
