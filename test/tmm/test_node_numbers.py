"""Node numbers are 64-bit: every call takes numbers up to +-(2^47 - 1)."""

import numpy as np
import pycanha_core as pcc
import pytest

tmm = pcc.tmm
Entity = pcc.parameters.Entity

BIG = 3_000_000_000  # above the 32-bit range
LARGEST = 2**47 - 1
NUMBERS = [BIG, -BIG, LARGEST, -LARGEST]


def _node(number, temperature=0.0, node_type=tmm.NodeType.DIFFUSIVE):
    node = tmm.Node(number)
    node.T = temperature
    node.type = node_type
    return node


@pytest.fixture
def model():
    """Nodes 1, +-BIG and +-LARGEST, with T = position, coupled in a chain."""
    model = tmm.ThermalMathematicalModel("big")
    for position, number in enumerate([1, *NUMBERS]):
        model.add_node(_node(number, float(position)))
    for first, second in zip([1, *NUMBERS], NUMBERS):
        model.add_conductive_coupling(first, second, 0.5)
        model.add_radiative_coupling(first, second, 0.25)
    return model


def test_nodes_are_stored_and_found(model):
    nodes = model.nodes
    assert list(nodes.node_numbers()) == [-LARGEST, -BIG, 1, BIG, LARGEST]
    assert nodes.node_numbers().dtype == np.int64
    for position, number in enumerate([1, *NUMBERS]):
        assert nodes.is_node(number)
        assert nodes.get_T(number) == position
        assert nodes.get_node_from_node_num(number).node_num == number
        assert nodes.get_node_num_from_idx(nodes.get_idx_from_node_num(number)) == number
    assert not nodes.is_node(BIG + 1)


def test_numbers_beyond_the_range_are_no_nodes(model):
    for number in (2**47, -(2**47), 2**63 - 1):
        model.add_node(number)
        assert not model.nodes.is_node(number)
        assert model.nodes.get_idx_from_node_num(number) is None
    assert model.nodes.num_nodes == 5
    with pytest.raises(TypeError):
        model.nodes.is_node(2**63)


@pytest.mark.parametrize("number", NUMBERS)
@pytest.mark.parametrize(
    "quantity", ["T", "C", "qs", "qa", "qe", "qi", "qr", "a", "fx", "fy", "fz", "eps", "aph"]
)
def test_every_getter_setter_and_pointer(model, number, quantity):
    nodes = model.nodes
    assert getattr(nodes, f"set_{quantity}")(number, 0.5) is True
    assert getattr(nodes, f"get_{quantity}")(number) == 0.5
    assert getattr(nodes, f"get_{quantity}_value_pointer")(number) != 0
    node = nodes.get_node_from_node_num(number)
    assert getattr(node, quantity) == 0.5


@pytest.mark.parametrize("number", NUMBERS)
def test_types_and_removal(model, number):
    nodes = model.nodes
    assert nodes.get_type(number) == tmm.NodeType.DIFFUSIVE
    assert nodes.set_type(number, tmm.NodeType.BOUNDARY)
    assert nodes.get_type(number) == tmm.NodeType.BOUNDARY
    assert nodes.set_types([number], tmm.NodeType.DIFFUSIVE).accepted == 1
    assert nodes.get_type(number) == tmm.NodeType.DIFFUSIVE
    model.network.remove_node(number)
    assert not nodes.is_node(number)


@pytest.mark.parametrize("name", ["conductive_couplings", "radiative_couplings"])
def test_couplings(model, name):
    couplings = getattr(model, name)
    value = 0.5 if name == "conductive_couplings" else 0.25
    assert couplings.get_coupling_value(BIG, 1) == value
    assert couplings.get_coupling_value(LARGEST, -LARGEST) == value
    couplings.set_coupling_value(-BIG, BIG, 0.75)
    assert couplings.get_coupling_value(BIG, -BIG) == 0.75
    node_1, node_2, values = couplings.to_arrays()
    assert node_1.dtype == np.int64
    assert {frozenset(pair) for pair in zip(node_1.tolist(), node_2.tolist())} == {
        frozenset(pair) for pair in zip([1, *NUMBERS], NUMBERS)
    }
    np.testing.assert_array_equal(couplings.get_values(node_1, node_2), values)


def test_generic_couplings_and_coupling_objects():
    nodes = tmm.Nodes()
    nodes.add_node(tmm.Node(BIG))
    nodes.add_node(tmm.Node(LARGEST))
    couplings = tmm.Couplings(nodes)
    couplings.add_coupling(tmm.Coupling(BIG, LARGEST, 2.0))
    assert couplings.coupling_exists(LARGEST, BIG)
    assert couplings.get_coupling_value_address(BIG, LARGEST) != 0
    coupling = couplings.get_coupling_from_coupling_idx(0)
    assert (coupling.node_1, coupling.node_2) == (BIG, LARGEST)


def test_bulk_calls(model):
    numbers = np.array([5_000_000_000, 6_000_000_000])
    assert model.add_nodes(numbers, T=np.array([7.0, 8.0])).accepted == 2
    assert model.nodes.get_T(6_000_000_000) == 8.0
    report = model.add_conductive_couplings(
        np.array([5_000_000_000, 2**47]), np.array([1, 1]), np.array([0.1, 0.2])
    )
    assert (report.accepted, report.rejected) == (1, 1)
    np.testing.assert_array_equal(
        model.nodes.get_values(tmm.NodeAttribute.T, np.array(NUMBERS)), [1.0, 2.0, 3.0, 4.0]
    )


def test_flows(model):
    # Q = GL (T1 - T2), the flow into the first node.
    pair = model.flow_conductive(1, BIG)
    assert pair == pytest.approx(0.5 * (model.nodes.get_T(BIG) - model.nodes.get_T(1)))
    assert model.flow_conductive([1], [BIG]) == pytest.approx(pair)
    assert model.network.flow_conductive(1, BIG) == pytest.approx(pair)
    assert model.flow_radiative([1], [BIG]) == pytest.approx(model.flow_radiative(1, BIG))


def test_entities_and_formulas(model):
    entity = model.entity("T3000000000")
    assert entity.node_1 == BIG
    assert entity.string_representation() == "T3000000000"
    assert entity == Entity.t(model.network, BIG) == model.entities.temperature(BIG)
    coupling = model.entities.conductive_coupling(-LARGEST, LARGEST)
    assert (coupling.node_1, coupling.node_2) == (-LARGEST, LARGEST)
    assert coupling.get_value() == 0.5

    model.formulas.add_formula("QI1", "2 * T3000000000")
    model.formulas.apply_formulas()
    assert model.nodes.get_qi(1) == 2.0 * model.nodes.get_T(BIG)


def test_solver_output_and_report():
    model = tmm.ThermalMathematicalModel("solve")
    model.add_node(_node(BIG, 0.0))
    model.add_node(_node(LARGEST, 10.0, tmm.NodeType.BOUNDARY))
    model.nodes.set_C(BIG, 1.0)
    model.nodes.set_qi(BIG, 10.0)
    model.add_conductive_coupling(BIG, LARGEST, 5.0)
    solver = pcc.solvers.transient.CrankNicolson(model)
    solver.set_simulation_time(0.0, 1.0, 0.5, 0.5)
    solver.output_attributes = pcc.solvers.all_output_attributes() - {pcc.DataModelAttribute.JAC}
    solver.initialize()
    solver.solve()
    output = solver.output_model
    assert output.node_numbers == [BIG, LARGEST]
    # One (time, flow) row per stored time.
    flow = output.flow_conductive(BIG, LARGEST, 0.0, 1.0)
    np.testing.assert_allclose(flow[:, 0], output.T.times)
    np.testing.assert_allclose(flow[:, 1], 5.0 * (10.0 - output.T.values[:, 0]))

    # A radiative coupling needs more than one iteration.
    model.add_radiative_coupling(BIG, LARGEST, 1.0)
    steady = pcc.solvers.steady.SteadyState(model)
    steady.max_iterations = 1
    steady.initialize()
    steady.solve()
    assert steady.report().nonconverged[0].node == BIG

    named = tmm.DataModel([BIG, LARGEST])
    assert named.node_numbers == [BIG, LARGEST]


def test_geometry_node_numbers():
    gmm = pcc.gmm
    mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    mesh.side1_material = gmm.BulkMaterial("alu", 2700.0, 160.0, 900.0)
    mesh.side1_thick = 0.002
    mesh.node1_start = BIG
    mesh.node1_step = 10_000_000_000
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    second = BIG + 10_000_000_000
    assert mesh.node_of(1, 0, 1) == second

    model = tmm.ThermalModel("plate")
    rectangle = gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    model.gmm.add(gmm.GeometryItem("plate", rectangle, mesh))
    model.build_tmm_from_gmm()
    assert list(model.tmm.nodes.node_numbers()) == [BIG, second]
    model.gmm.create_mesh()
    assert len(model.gmm.faces_of_node(second)) == 1

    part = pcc.conduction.build_network_part(
        model.gmm.get_item("plate"), gmm.CoordinateTransformation()
    )
    np.testing.assert_array_equal(part.node_numbers, [BIG, second])
    np.testing.assert_array_equal(part.coupling_node_2, [second])


def test_face_to_node_aggregation():
    from scipy.sparse import csr_matrix

    rad = pcc.radiative
    numbers = np.array([LARGEST, -1, BIG, LARGEST])
    np.testing.assert_array_equal(rad.aggregate_nodes(numbers), [BIG, LARGEST])
    assert rad.aggregate_nodes(numbers).dtype == np.int64

    faces = np.zeros((4, 4))
    faces[0, 2] = 1.0  # LARGEST - BIG
    faces[2, 3] = 0.5  # BIG - LARGEST
    result = rad.aggregate_matrix(csr_matrix(faces), numbers)
    np.testing.assert_allclose(result.matrix.toarray(), [[0.0, 1.5], [0.0, 0.0]])
    # An int32 array converts exactly.
    small = rad.aggregate_flux(
        np.array([1.0, 2.0]), np.array([2, 1], dtype=np.int32), np.array([3.0, 4.0])
    )
    np.testing.assert_allclose(small, [8.0, 3.0])
