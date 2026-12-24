"""Who made each node, value and coupling, and who may overwrite it."""

import numpy as np
import pycanha_core as pcc
import pytest

par = pcc.parameters
tmm = pcc.tmm
A = tmm.NodeAttribute
Origin = par.Origin

BUILDER = Origin.CONDUCTION_BUILDER
FILE = Origin.ESATAN_TMM_READER
USER = Origin.USER


def owners(**makers):
    return tmm.NodeOwners(**makers)


@pytest.fixture
def model():
    """Nodes 1, 2 of the builder, 3 of a file and 4 of the user."""
    model = tmm.ThermalMathematicalModel("makers")
    model.add_nodes(
        np.array([1, 2]), T=np.array([1.0, 2.0]), C=np.array([10.0, 20.0]), source=BUILDER
    )
    model.add_nodes(np.array([3]), C=np.array([30.0]), source=FILE)
    model.add_nodes(np.array([4]), C=np.array([40.0]))
    return model


def test_which_producer_may_write():
    assert par.may_overwrite(USER, FILE)
    assert par.may_overwrite(FILE, BUILDER)
    assert par.may_overwrite(BUILDER, BUILDER)
    assert par.may_overwrite(BUILDER, Origin.NONE)
    assert not par.may_overwrite(BUILDER, FILE)
    assert not par.may_overwrite(FILE, USER)


class TestNodes:
    def test_the_makers_of_the_nodes(self, model):
        nodes = model.nodes
        assert nodes.owners(1) == owners(geometry=True)
        assert nodes.owners(3) == owners(file=True)
        assert nodes.owners(4) == owners(user=True)
        assert nodes.owners(5) is None
        model.add_node(5)
        assert nodes.owners(5) == owners(user=True)
        assert repr(nodes.owners(3)) == "NodeOwners(geometry=False, file=True, user=False)"

    def test_a_value_starts_with_its_maker_or_with_nobody(self, model):
        nodes = model.nodes
        assert nodes.source(1, A.C) == BUILDER
        assert nodes.source(3, A.C) == FILE
        assert nodes.source(1, A.QI) == Origin.NONE
        assert nodes.source(9, A.C) is None

    def test_a_setter_is_the_user(self, model):
        nodes = model.nodes
        nodes.set_C(3, 31.0)
        assert nodes.source(3, A.C) == USER
        nodes.set_fy(1, 0.5)
        assert nodes.source(1, A.FX) == nodes.source(1, A.FZ) == USER
        assert nodes.source(2, A.FX) == Origin.NONE

    @pytest.mark.parametrize(
        ("source", "taken"), [(BUILDER, [1, 2]), (FILE, [1, 2, 3]), (USER, [1, 2, 3, 4])]
    )
    def test_a_bulk_write_follows_the_ranks(self, model, source, taken):
        nodes = model.nodes
        numbers = np.array([1, 2, 3, 4])
        before = nodes.get_values(A.C, numbers)
        report = nodes.set_values(A.C, numbers, np.full(4, 7.0), source=source)
        assert (report.accepted, report.kept, report.rejected) == (4, 4 - len(taken), 0)
        assert f"kept={4 - len(taken)}" in repr(report)
        for position, number in enumerate(numbers.tolist()):
            if number in taken:
                assert nodes.get_C(number) == 7.0
                assert nodes.source(number, A.C) == source
            else:
                assert nodes.get_C(number) == before[position]

    def test_nobody_writes_nothing(self, model):
        nodes = model.nodes
        report = nodes.set_values(A.C, np.array([1]), np.array([5.0]), source=Origin.NONE)
        assert report.accepted == 0
        assert model.add_nodes(np.array([8]), source=Origin.NONE).accepted == 0
        assert nodes.get_C(1) == 10.0
        assert not nodes.is_node(8)

    def test_the_default_source_is_the_user(self, model):
        model.nodes.set_values(A.T, np.array([1]), np.array([5.0]))
        assert model.nodes.source(1, A.T) == USER

    def test_a_node_of_a_submodel(self, model):
        panel = model.add_submodel("panel")
        model.add_nodes(np.array([1]), C=np.array([5.0]), submodel=panel, source=FILE)
        nodes = model.nodes
        assert nodes.owners(1, submodel=panel) == owners(file=True)
        assert nodes.source(1, A.C, submodel=panel) == FILE
        assert nodes.source(1, A.C) == BUILDER
        nodes.set_values(A.C, np.array([1]), np.array([6.0]), submodel=panel, source=BUILDER)
        assert nodes.get_C(1, submodel=panel) == 5.0

    def test_the_record_by_internal_index(self, model):
        sources = model.nodes.sources()
        quantity = tmm.quantity_of(A.FY)
        assert quantity == tmm.NodeQuantity.POSITION
        assert sources.size(quantity) == 4
        assert sources.origin(tmm.NodeQuantity.C, 2) == FILE
        assert sources.owners(3) == owners(user=True)
        assert sources.memory_bytes() > 0
        with pytest.raises(IndexError):
            sources.owners(4)
        # It follows the model.
        model.nodes.remove_node(1)
        assert sources.origin(tmm.NodeQuantity.C, 1) == FILE

    def test_a_user_value_removes_a_formula_of_a_lower_rank(self, model):
        formulas = model.formulas
        entities = model.entities
        generated = [
            par.GeneratedFormula(entities.capacity(n), "5.0") for n in (1, 2, 3)
        ]
        report = formulas.add_generated_formulas(BUILDER, generated)
        # The capacity of node 3 is a file's.
        assert (report.added, report.kept_value) == (2, 1)
        model.nodes.set_C(1, 9.0)
        assert "C1" not in formulas
        assert "C2" in formulas
        formulas.apply_formulas()
        assert (model.nodes.get_C(1), model.nodes.get_C(2)) == (9.0, 5.0)

    def test_a_write_during_a_solve_changes_the_value_only(self, basic_tm):
        model = basic_tm.tmm
        nodes = model.nodes
        nodes.add_nodes(np.array([50]), C=np.array([1.0]), source=BUILDER)
        model.add_conductive_coupling(50, 99, 1.0)
        seen = []

        def callback(context):
            seen.append(context.tmm.nodes.solving())
            context.tmm.nodes.set_C(50, 2.0)

        basic_tm.callbacks.solver_loop = callback
        solver = basic_tm.solvers.steady.steady_state
        solver.max_iterations = 100
        solver.initialize()
        solver.solve()
        assert set(seen) == {True}
        assert not nodes.solving()
        assert nodes.get_C(50) == 2.0
        assert nodes.source(50, A.C) == BUILDER


class TestCouplings:
    @pytest.fixture(params=["conductive_couplings", "radiative_couplings"])
    def couplings(self, model, request):
        couplings = getattr(model, request.param)
        couplings.add_couplings(np.array([1]), np.array([2]), np.array([1.0]), source=BUILDER)
        couplings.add_couplings(np.array([2]), np.array([3]), np.array([2.0]), source=FILE)
        couplings.add_coupling(3, 4, 3.0)
        return couplings

    def test_who_made_a_coupling(self, couplings):
        assert couplings.source(2, 1) == BUILDER
        assert couplings.source(2, 3) == FILE
        assert couplings.source(3, 4) == USER
        assert couplings.source(1, 4) is None
        assert couplings.source(1, 9) is None

    @pytest.mark.parametrize("call", ["add_couplings", "set_values"])
    @pytest.mark.parametrize("dtype", [np.int64, np.int32])
    def test_a_bulk_write_follows_the_ranks(self, couplings, call, dtype):
        first, second = np.array([1, 2, 3], dtype=dtype), np.array([2, 3, 4], dtype=dtype)
        report = getattr(couplings, call)(first, second, np.full(3, 9.0), source=Origin.RADIATIVE)
        assert (report.accepted, report.kept) == (3, 2)
        np.testing.assert_array_equal(couplings.get_values(first, second), [9.0, 2.0, 3.0])
        assert couplings.source(1, 2) == Origin.RADIATIVE
        report = getattr(couplings, call)(first, second, np.full(3, 8.0), source=FILE)
        assert report.kept == 1
        assert getattr(couplings, call)(first, second, np.full(3, 7.0)).kept == 0
        assert couplings.source(1, 2) == couplings.source(2, 3) == USER

    def test_a_single_write_is_the_user(self, couplings):
        couplings.set_coupling_value(1, 2, 5.0)
        assert couplings.source(1, 2) == USER

    def test_nobody_writes_nothing(self, couplings):
        report = couplings.add_couplings(
            np.array([1]), np.array([4]), np.array([1.0]), source=Origin.NONE
        )
        assert (report.accepted, report.rejected) == (0, 1)

    def test_the_source_is_a_keyword(self, couplings):
        with pytest.raises(TypeError):
            couplings.add_couplings(
                np.array([1]), np.array([4]), np.ones(1), tmm.CouplingMerge.SUM, BUILDER
            )

    def test_submodels(self, model):
        panel = model.add_submodel("panel")
        model.add_nodes(np.array([1, 2]), submodel=panel)
        ends = {"submodel_1": panel, "submodel_2": 0}
        one, two, value = np.array([1]), np.array([2]), np.array([4.0])
        assert model.add_radiative_couplings(
            one, two, value, source=Origin.RADIATIVE, **ends
        ).accepted
        couplings = model.radiative_couplings
        assert couplings.source(1, 2, **ends) == Origin.RADIATIVE
        assert couplings.source(1, 2) is None
        assert couplings.set_values(one, two, value, source=FILE, **ends).accepted == 1
        assert couplings.source(1, 2, **ends) == FILE

    def test_the_calls_of_the_model(self, model):
        one, two, value = np.array([1]), np.array([2]), np.array([4.0])
        model.add_conductive_couplings(one, two, value, source=BUILDER)
        assert model.conductive_couplings.source(1, 2) == BUILDER
        # A user formula of the coupling stays, one of the builder goes.
        formulas = model.formulas
        entity = model.entities.conductive_coupling(1, 2)
        formulas.add_generated_formulas(BUILDER, [par.GeneratedFormula(entity, "6.0")])
        assert entity in formulas
        model.add_conductive_couplings(one, two, value)
        assert entity not in formulas

    def test_append_couplings(self, model):
        index = np.array([0, 1])
        report = model.conductive_couplings.append_couplings(
            index, index + 1, np.array([1.0, 2.0]), source=BUILDER
        )
        assert report.accepted == 2
        assert model.conductive_couplings.source(2, 3) == BUILDER


class TestBlocks:
    @pytest.fixture
    def matrices(self, model):
        model.nodes.set_types([3, 4], tmm.NodeType.BOUNDARY)
        model.add_conductive_couplings(
            np.array([1, 1, 3]), np.array([2, 3, 4]), np.array([1.0, 2.0, 3.0]), source=BUILDER
        )
        model.add_conductive_coupling(2, 4, 4.0)
        return model.conductive_couplings.matrices()

    def test_each_block(self, matrices):
        block = tmm.CouplingBlock
        np.testing.assert_array_equal(matrices.sparse(block.DD).toarray(), [[0, 1], [0, 0]])
        np.testing.assert_array_equal(matrices.sparse(block.DB).toarray(), [[2, 0], [0, 4]])
        np.testing.assert_array_equal(matrices.sparse(block.BB).toarray(), [[0, 3], [0, 0]])

    def test_the_makers_of_a_block(self, matrices):
        sources = matrices.sources(tmm.CouplingBlock.DB)
        # The coupling added on its own is recorded, and laid out by compress().
        assert (len(sources.laid_out()), sources.pending_count()) == (1, 1)
        matrices.compress()
        assert sources.pending_count() == 0
        laid_out = sources.laid_out()
        assert laid_out.dtype == np.uint8
        assert [Origin(int(value)) for value in laid_out] == [BUILDER, USER]
        assert sources.memory_bytes() > 0
        assert matrices.get_source_from_idx(0, 2) == BUILDER
        assert matrices.get_source_from_idx(0, 3) is None
        assert not matrices.solving()

    def test_the_writes_by_index_tell_whether_they_wrote(self, matrices):
        assert matrices.add_ovw_coupling_from_node_idxs(0, 1, 5.0) is True
        assert matrices.add_new_coupling_from_node_idxs(0, 3, 5.0) is True
        assert matrices.add_new_coupling_from_node_idxs(0, 3, 6.0) is False
        assert matrices.add_sum_coupling_from_node_idxs(0, 3, 1.0) is True
        assert matrices.get_conductor_value_from_idx(0, 3) == 6.0
        assert matrices.set_conductor_value_from_idx(0, 1, 7.0) is True
        assert matrices.set_conductor_value_from_idx(1, 2, 7.0) is False
        assert matrices.set_conductor_value_from_idx(0, 1, -1.0) is False


class TestStatus:
    def test_values_leave_it_alone(self, model):
        model.parameters.add_parameter("p", 1.0)
        model.formulas.add_formula("QI1", "p")
        model.add_conductive_coupling(1, 2, 1.0)
        before = model.status()
        model.parameters.set_parameter("p", 2.0)
        model.formulas.apply_formulas()
        model.nodes.set_T(1, 5.0)
        model.conductive_couplings.set_coupling_value(1, 2, 3.0)
        assert model.status() == before

    def test_each_counter_moves_with_its_part(self, model):
        def changed(change):
            before = model.status()
            change()
            after = model.status()
            assert after != before
            return (
                after.structure != before.structure,
                after.formulas != before.formulas,
                after.parameters != before.parameters,
            )

        assert changed(lambda: model.add_node(9)) == (True, False, False)
        assert changed(lambda: model.formulas.add_formula("QI1", 1.0)) == (False, True, False)
        assert changed(lambda: model.parameters.add_parameter("p", 1.0)) == (False, False, True)
        assert model.status().structure == model.structure_versions()
        assert model.status().formulas == model.formulas.structure_version()
        assert model.status().parameters == model.parameters.get_structure_version()
