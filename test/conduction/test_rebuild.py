"""A gmm -> tmm build into a model that is not empty."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

gmm = pcc.gmm
tmm = pcc.tmm
Origin = pcc.parameters.Origin
ExistingValues = tmm.ExistingValues
LostItems = tmm.LostItems
SharedNodes = tmm.SharedNodes

BUILDER = Origin.CONDUCTION_BUILDER
FILE = Origin.ESATAN_TMM_READER
THIRD = 1.0 / 3.0


def plate_mesh(cuts):
    """Unit bulk and thickness: a conductance is a shape factor, a capacity an area."""
    mesh = gmm.ThermalMesh(list(cuts), [0.0, 1.0])
    mesh.side1_material = gmm.BulkMaterial("unit", 1.0, 1.0, 1.0)
    mesh.side1_thick = 1.0
    mesh.node1_start = 1
    mesh.node1_step = 1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    return mesh


def rectangle(length):
    return gmm.Rectangle(np.zeros(3), np.array([length, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))


class Plate:
    """A unit plate cut into `parts` equal parts: nodes 1, 2, ... in a chain."""

    def __init__(self, parts):
        self.model = tmm.ThermalModel("plate")
        self.item = gmm.GeometryItem("plate", rectangle(1.0), self.mesh(parts))
        self.model.gmm.add(self.item)
        self.report = self.build()

    @staticmethod
    def mesh(parts):
        return plate_mesh(np.linspace(0.0, 1.0, parts + 1))

    @property
    def tmm(self):
        return self.model.tmm

    @property
    def gl(self):
        return self.model.tmm.conductive_couplings

    def build(self, **existing):
        options = pcc.conduction.TmmBuildOptions(
            existing=tmm.ExistingDataOptions(**existing)
        )
        return self.model.build_tmm_from_gmm(options)

    def remesh(self, parts, **existing):
        self.item.thermal_mesh = self.mesh(parts)
        return self.build(**existing).existing

    def reshape(self, length, **existing):
        self.item.primitive = rectangle(length)
        return self.build(**existing).existing


def counts(report):
    """The counts of a report that are not zero."""
    names = [
        "nodes_added",
        "nodes_removed",
        "nodes_released",
        "nodes_shared",
        "couplings_added",
        "couplings_removed",
        "user_values_kept",
        "file_values_kept",
        "values_replaced",
        "formulas_removed",
        "formulas_deleted",
        "lost_items_dropped",
    ]
    return {name: getattr(report, name) for name in names if getattr(report, name)}


def test_a_build_into_an_empty_model():
    plate = Plate(2)
    assert not plate.report.existing.merged
    assert counts(plate.report.existing) == {}
    assert plate.gl.source(1, 2) == BUILDER
    assert plate.tmm.nodes.owners(1) == tmm.NodeOwners(geometry=True)


class TestRemesh:
    @pytest.fixture
    def plate(self):
        """Two nodes, with data of the user and of a file.

        A user boundary node 100 coupled to node 2, a file node 200 coupled to
        node 1, and a user value on the coupling of the builder.
        """
        plate = Plate(2)
        model = plate.tmm
        model.add_nodes(np.array([100]), type=tmm.NodeType.BOUNDARY, T=np.array([10.0]))
        model.add_nodes(np.array([200]), C=np.array([4.0]), source=FILE)
        model.add_conductive_couplings(
            np.array([1]), np.array([200]), np.array([0.3]), source=FILE
        )
        model.add_conductive_coupling(2, 100, 0.5)
        model.conductive_couplings.set_coupling_value(1, 2, 7.0)
        model.parameters.add_parameter("k", 0.25)
        model.formulas.add_formula("GL(2,100)", "2 * k")
        return plate

    def test_it_keeps_the_data_of_the_user_and_of_a_file(self, plate):
        report = plate.remesh(3)
        assert report.merged and not report.in_place
        assert counts(report) == {"nodes_added": 1, "couplings_added": 1, "user_values_kept": 1}
        couplings = plate.gl
        assert couplings.get_coupling_value(1, 2) == 7.0
        assert couplings.source(1, 2) == Origin.USER
        assert couplings.get_coupling_value(1, 200) == 0.3
        assert couplings.source(1, 200) == FILE
        assert couplings.get_coupling_value(2, 100) == 0.5
        assert couplings.get_coupling_value(2, 3) == pytest.approx(3.0)
        nodes = plate.tmm.nodes
        assert nodes.get_C(1) == pytest.approx(THIRD)
        assert nodes.get_C(3) == pytest.approx(THIRD)
        assert (nodes.get_C(200), nodes.get_T(100)) == (4.0, 10.0)
        assert "GL(2,100)" in plate.tmm.formulas

    def test_a_lost_item_raises_and_nothing_is_written(self, plate):
        status = plate.tmm.status()
        with pytest.raises(ValueError, match="100"):
            plate.remesh(1)
        assert plate.tmm.status() == status
        assert plate.tmm.nodes.get_C(1) == pytest.approx(0.5)

    def test_drop_removes_the_lost_items(self, plate):
        report = plate.remesh(1, lost_items=LostItems.DROP)
        # The coupling and the formula on (2, 100), and the user value on (1, 2).
        assert report.nodes_removed == 1
        assert report.lost_items_dropped >= 2
        assert not plate.tmm.nodes.is_node(2)
        assert plate.tmm.nodes.is_node(100)
        assert len(plate.tmm.formulas) == 0
        assert plate.gl.source(1, 200) == FILE

    @pytest.mark.parametrize(
        ("values", "coupling", "capacity"),
        [
            (ExistingValues.KEEP, 0.0, 9.0),
            (ExistingValues.REPLACE_ZERO, 3.0, 9.0),
            (ExistingValues.REPLACE_ALL, 3.0, THIRD),
        ],
    )
    def test_the_values_option(self, values, coupling, capacity):
        plate = Plate(3)
        plate.gl.set_coupling_value(1, 2, 0.0)
        plate.tmm.nodes.set_C(2, 9.0)
        report = plate.build(values=values).existing
        replaced = {
            ExistingValues.KEEP: 0,
            ExistingValues.REPLACE_ZERO: 1,
            ExistingValues.REPLACE_ALL: 2,
        }[values]
        assert (report.user_values_kept, report.values_replaced) == (2 - replaced, replaced)
        assert plate.gl.get_coupling_value(1, 2) == pytest.approx(coupling)
        assert plate.tmm.nodes.get_C(2) == pytest.approx(capacity)

    def test_a_node_that_the_user_also_made(self):
        plate = Plate(2)
        plate.tmm.add_nodes(np.array([3]), C=np.array([5.0]))
        with pytest.raises(ValueError, match="3"):
            plate.remesh(3)
        report = plate.remesh(3, shared_nodes=SharedNodes.SHARE)
        assert report.nodes_shared == 1
        nodes = plate.tmm.nodes
        assert nodes.owners(3) == tmm.NodeOwners(geometry=True, user=True)
        assert nodes.get_C(3) == 5.0
        assert plate.gl.get_coupling_value(2, 3) == pytest.approx(3.0)
        # Once the builder leaves it, it is the user's again.
        assert plate.remesh(2).nodes_released == 1
        assert nodes.owners(3) == tmm.NodeOwners(user=True)


class TestSolvers:
    @pytest.fixture
    def plate(self):
        """A chain of three nodes with 6 W into node 1 and node 3 at 10 K."""
        plate = Plate(3)
        plate.tmm.nodes.set_type(3, tmm.NodeType.BOUNDARY)
        plate.tmm.nodes.set_T(3, 10.0)
        plate.tmm.nodes.set_qi(1, 6.0)
        return plate

    def test_a_reshape_goes_on_without_initialize(self, plate):
        solver = pcc.solvers.steady.SteadyState(plate.tmm)
        solver.initialize()
        solver.solve()
        # Two links of 1 / (1/3).
        assert plate.tmm.nodes.get_T(1) == pytest.approx(10.0 + 2.0 * 6.0 / 3.0)

        status = plate.tmm.status()
        report = plate.reshape(2.0)
        assert report.in_place
        assert plate.tmm.status() == status
        assert solver.is_initialized()
        solver.solve()
        assert plate.tmm.nodes.get_T(1) == pytest.approx(10.0 + 2.0 * 6.0 / 1.5)

    def test_a_remesh_needs_initialize(self, plate):
        solver = pcc.solvers.steady.SteadyState(plate.tmm)
        solver.initialize()
        plate.remesh(4)
        assert not solver.is_initialized()
        with pytest.raises(pcc.solvers.ModelChangedError):
            solver.solve()
        solver.initialize()
        solver.solve()
        assert solver.converged

    def test_it_is_refused_during_a_solve(self, plate):
        model = plate.model
        model.callbacks.solver_loop = lambda context: plate.remesh(4)
        solver = model.solvers.steady.steady_state
        solver.initialize()
        with pytest.raises(RuntimeError):
            solver.solve()
        assert plate.tmm.nodes.num_nodes == 3


def test_an_area_of_the_user_stays():
    plate = Plate(2)
    plate.tmm.nodes.set_a(1, 9.0)
    report = pcc.conduction.assign_node_areas(plate.model)
    assert (report.accepted, report.kept) == (2, 1)
    assert plate.tmm.nodes.get_a(1) == 9.0
    assert plate.tmm.nodes.get_a(2) == pytest.approx(0.5)


def test_the_options():
    options = pcc.conduction.TmmBuildOptions()
    assert options.existing.values == ExistingValues.KEEP
    assert options.existing.lost_items == LostItems.RAISE
    assert options.existing.shared_nodes == SharedNodes.RAISE
    options.existing.lost_items = LostItems.DROP  # edited in place
    assert options.existing.lost_items == LostItems.DROP
    assert "DROP" in repr(options.existing)


def test_an_exception_in_a_cut_reaches_python():
    """The cuts run on worker threads."""
    model = tmm.ThermalModel("cut")

    def cylinder(end_angle):
        return gmm.Cylinder(
            np.array([0.5, 0.5, -1.0]),
            np.array([0.5, 0.5, 1.0]),
            np.array([1.5, 0.5, -1.0]),
            0.2,
            0.0,
            end_angle,
        )

    items = []
    for number in range(8):
        mesh = plate_mesh([0.0, 0.5, 1.0])
        mesh.node1_start = 1 + 10 * number
        plate = gmm.GeometryItem(f"plate_{number}", rectangle(1.0), mesh)
        cutter = gmm.GeometryItem(
            f"cutter_{number}", cylinder(2.0 * math.pi), gmm.ThermalMesh()
        )
        model.gmm.add(gmm.GeometryGroupCutted(f"cut_{number}", [plate], [cutter]))
        items.append(cutter)
    model.build_tmm_from_gmm()
    status = model.tmm.status()
    # An open cutter is refused when a group is made, but not when the
    # primitive of the item changes later.
    items[5].primitive = cylinder(math.pi)
    with pytest.raises((ValueError, RuntimeError), match="closed solid"):
        model.build_tmm_from_gmm()
    assert model.tmm.status() == status
