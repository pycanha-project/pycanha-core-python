"""RadiativeRetracer on a device."""

import gc
import sys

import numpy as np
import pycanha_core as pcc
import pytest

gmm = pcc.gmm
rad = pcc.radiative
solvers = pcc.solvers
ExistingValues = pcc.tmm.ExistingValues

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin" and not any(d.ray_tracing for d in rad.enumerate_devices()),
    reason="no ray-tracing-capable Metal GPU",
)

SPACE = 1000
STEFAN_BOLTZMANN = 5.670374419e-8


def emissivity(temperature):
    """0.2 at 200 K to 0.9 at 400 K, held outside."""
    return 0.2 + 0.7 * (min(max(temperature, 200.0), 400.0) - 200.0) / 200.0


def paint():
    material = gmm.OpticalMaterial("paint", 0.5, 0.3)
    material.emissivity_ir_table = "eps_paint"
    return material


def one_sided(material, node):
    mesh = gmm.ThermalMesh()
    mesh.side1_optical = material
    mesh.node1_start = node
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    return mesh


def lone_plate():
    """A unit plate facing +z, painted on side 1, node 1."""
    model = gmm.GeometryModel("plate")
    rectangle = gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    model.add(gmm.GeometryItem("plate", rectangle, one_sided(paint(), 1)))
    return model


def make_tmm(temperatures, dissipation=200.0):
    return fill(pcc.tmm.ThermalMathematicalModel("tmm"), temperatures, dissipation)


def fill(model, temperatures, dissipation=200.0):
    numbers = np.arange(1, len(temperatures) + 1)
    model.add_nodes(numbers, T=np.array(temperatures), C=np.full(len(numbers), 500.0))
    model.add_nodes(np.array([SPACE]), type=pcc.NodeType.BOUNDARY, T=np.array([3.0]))
    model.nodes.set_qi(1, dissipation)
    model.parameters.add_table(
        "eps_paint", pcc.tmm.LookupTable1D(np.array([200.0, 400.0]), np.array([0.2, 0.9]))
    )
    return model


def options(**changes):
    return rad.RetracerOptions(trace=rad.TraceSettings(rays_per_face=2000, seed=1), **changes)


@pytest.fixture(scope="module")
def device():
    return rad.Device.create()


@pytest.fixture
def model():
    return make_tmm([300.0])


def coupling(model, first=1, second=SPACE):
    return model.radiative_couplings.get_coupling_value(first, second)


class TestLonePlate:
    """Everything the plate emits leaves to space: GR = A eps(T)."""

    def test_initialize_writes_the_couplings(self, device, model):
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
        assert isinstance(retracer, solvers.Retracer)
        assert retracer.space_node == SPACE
        assert not retracer.is_initialized()
        retracer.initialize()
        assert retracer.is_initialized()
        assert coupling(model) == pytest.approx(emissivity(300.0), rel=1e-6)

        statistics = retracer.statistics()
        # Three pattern states and the current temperatures.
        assert statistics.initialize_traces == statistics.traces == 4
        assert statistics.pattern_couplings == 1
        assert statistics.faces_without_node == 0
        assert statistics.overflow_couplings == 0
        assert statistics.overflow_share == 0.0
        assert statistics.space_total == pytest.approx(emissivity(300.0), rel=1e-6)
        assert statistics.inactive_total == pytest.approx(0.0, abs=1e-6)
        assert statistics.lost_total == pytest.approx(0.0, abs=1e-6)
        assert statistics.intra_node_total == pytest.approx(0.0, abs=1e-6)
        assert statistics.last_trace_time == statistics.trace_time == 0.0
        assert statistics.last_trace.total_rays == 2000
        assert statistics.existing.user_values_kept == 0

    def test_steady_state(self, device, model):
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
        retracer.initialize()
        solver = solvers.steady.SteadyState(model)
        solver.max_iterations = 100
        solver.tolerance = 1e-6
        solver.set_retracer(retracer)
        solver.initialize()
        solver.solve()
        assert solver.converged
        assert solver.retracer is retracer
        assert solver.report().retraces > 0
        temperature = model.nodes.get_T(1)
        radiated = STEFAN_BOLTZMANN * emissivity(temperature) * (temperature**4 - 3.0**4)
        assert radiated == pytest.approx(200.0, rel=1e-5)
        assert coupling(model) == pytest.approx(emissivity(temperature), rel=1e-5)
        assert retracer.statistics().trace_time > 0.0

    def test_transient_against_a_formula(self, device, model):
        def run(tmm, retracer):
            solver = solvers.transient.CrankNicolson(tmm)
            solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0)
            solver.max_iterations = 50
            solver.tolerance = 1e-6
            solver.set_retracer(retracer)
            solver.initialize()
            solver.solve()
            assert solver.converged
            return tmm.nodes.get_T(1)

        reference = make_tmm([300.0])
        reference.add_radiative_coupling(1, SPACE, 0.5)
        reference.formulas.add_formula(f"GR(1,{SPACE})", "eps_paint(T1)")
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
        retracer.initialize()
        assert run(model, retracer) == pytest.approx(run(reference, None), abs=1e-4)

    def test_a_threshold_traces_less(self, device):
        def retraces(threshold):
            tmm = make_tmm([300.0])
            retracer = rad.RadiativeRetracer(
                device,
                lone_plate(),
                tmm,
                SPACE,
                options(pattern_states=set(), retrace_dT=threshold),
            )
            retracer.initialize()
            assert retracer.statistics().initialize_traces == 1
            solver = solvers.transient.CrankNicolson(tmm)
            solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0)
            solver.max_iterations = 50
            solver.tolerance = 1e-3
            solver.set_retracer(retracer)
            solver.initialize()
            solver.solve()
            return solver.report().retraces

        uniform = retraces(5.0)
        assert uniform < retraces(0.0)
        assert retraces({1: 5.0}) == uniform

    def test_the_device_and_the_geometry_outlive_their_names(self, model):
        def make():
            return rad.RadiativeRetracer(rad.Device.create(), lone_plate(), model, SPACE, options())

        retracer = make()
        retracer.initialize()
        assert coupling(model) == pytest.approx(emissivity(300.0), rel=1e-6)

    def test_what_needs_another_initialize(self, device, model):
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
        retracer.initialize()
        solver = solvers.steady.SteadyState(model)
        solver.max_iterations = 100
        solver.tolerance = 1e-5
        solver.set_retracer(retracer)
        solver.initialize()
        assert solver.is_initialized()
        # New temperatures do not.
        model.nodes.set_T(1, 310.0)
        assert solver.is_initialized()
        # The values of the emissivity table do, for the retracer only.
        model.parameters.set_table_values("eps_paint", np.array([0.3, 0.8]))
        assert not retracer.is_initialized()
        assert not solver.is_initialized()
        with pytest.raises(solvers.ModelChangedError):
            solver.solve()
        retracer.initialize()
        assert solver.is_initialized()
        solver.solve()
        assert solver.converged

    @pytest.mark.parametrize(
        ("existing", "stored", "kept"),
        [
            (ExistingValues.KEEP, 0.5, True),
            (ExistingValues.KEEP, 0.0, True),
            (ExistingValues.REPLACE_ZERO, 0.5, True),
            (ExistingValues.REPLACE_ZERO, 0.0, False),
            (ExistingValues.REPLACE_ALL, 0.5, False),
        ],
    )
    def test_the_couplings_of_the_user(self, device, model, existing, stored, kept):
        model.add_radiative_coupling(1, SPACE, stored)
        retracer = rad.RadiativeRetracer(
            device,
            lone_plate(),
            model,
            SPACE,
            options(existing=pcc.tmm.ExistingCouplingOptions(existing)),
        )
        assert retracer.options().existing.values == existing
        retracer.initialize()
        report = retracer.statistics().existing
        expected = stored if kept else emissivity(300.0)
        assert coupling(model) == pytest.approx(expected, rel=1e-6)
        assert (report.user_values_kept, report.values_replaced) == ((1, 0) if kept else (0, 1))
        assert (report.file_values_kept, report.formulas_deleted) == (0, 0)


def test_couplings_outside_the_pattern_are_written_back(device):
    # Plate 1 emits nothing below 249 K and has an emissivity of 0.8 above
    # 251 K; it starts at 200 K, facing a grey plate 0.5 m above.
    geometry = gmm.GeometryModel("plates")
    switching = gmm.OpticalMaterial("switching", 0.0, 0.3)
    switching.emissivity_ir_table = "eps_switch"
    geometry.add(
        gmm.GeometryItem(
            "plate_1",
            gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
            one_sided(switching, 1),
        )
    )
    geometry.add(
        gmm.GeometryItem(
            "plate_2",
            gmm.Rectangle(
                np.array([0.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.5]), np.array([1.0, 0.0, 0.5])
            ),
            one_sided(gmm.OpticalMaterial("grey", 0.5, 0.5), 2),
        )
    )

    def run(states):
        tmm = make_tmm([200.0, 300.0], dissipation=300.0)
        tmm.nodes.set_C(1, 100.0)
        tmm.parameters.add_table(
            "eps_switch", pcc.tmm.LookupTable1D(np.array([249.0, 251.0]), np.array([0.0, 0.8]))
        )
        retracer = rad.RadiativeRetracer(
            device, geometry, tmm, SPACE, options(pattern_states=states)
        )
        retracer.initialize()
        solver = solvers.transient.CrankNicolson(tmm)
        solver.set_simulation_time(0.0, 500.0, 10.0, 10.0)
        solver.max_iterations = 100
        solver.tolerance = 1e-6
        solver.set_retracer(retracer)
        solver.initialize()
        solver.solve()
        assert solver.converged
        return tmm, retracer, solver

    partial, retracer, solver = run(set())
    assert solver.report().overflow_couplings == 2
    assert solver.report().overflow_share > 0.0
    assert not solver.is_initialized()
    assert not retracer.is_initialized()
    assert coupling(partial, 1, 2) > 0.0

    complete, _, solver = run({rad.PatternState.HIGH})
    assert solver.report().overflow_couplings == 0
    assert solver.is_initialized()
    for node in (1, 2):
        assert partial.nodes.get_T(node) == pytest.approx(complete.nodes.get_T(node), abs=1e-4)


class TestChecks:
    def test_the_options(self):
        defaults = rad.RetracerOptions()
        assert defaults.pattern_states == set(rad.PatternState)
        assert defaults.retrace_dT == 0.0
        assert defaults.write_back is True
        assert defaults.existing.values == ExistingValues.KEEP
        assert defaults.trace.rays_per_face == rad.TraceSettings().rays_per_face
        defaults.trace.rays_per_face = 10  # edited in place
        defaults.retrace_dT = {1: 2.0}
        assert defaults.trace.rays_per_face == 10
        assert defaults.retrace_dT == {1: 2.0}

    def test_the_options_are_fixed_when_it_is_made(self, device, model):
        given = options(retrace_dT=1.0, write_back=False)
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, given)
        given.retrace_dT = 5.0
        retracer.options().retrace_dT = 7.0
        assert retracer.options().retrace_dT == 1.0
        assert retracer.options().write_back is False

    def test_what_is_refused(self, device, model):
        with pytest.raises(ValueError):
            rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options(retrace_dT=-1.0))
        with pytest.raises(ValueError):
            rad.RadiativeRetracer(device, gmm.GeometryModel("empty"), model, SPACE)
        no_space = rad.RadiativeRetracer(device, lone_plate(), model, SPACE + 1, options())
        with pytest.raises(ValueError, match=str(SPACE + 1)):
            no_space.initialize()
        model.parameters.remove_table("eps_paint")
        with pytest.raises(ValueError, match="eps_paint"):
            rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options()).initialize()

    def test_it_cannot_be_a_base_class(self):
        with pytest.raises(TypeError):
            type("Derived", (rad.RadiativeRetracer,), {})

    def test_the_material_table_names_the_emissivity_table(self):
        geometry = lone_plate()
        geometry.create_mesh()
        table = geometry.material_table()
        assert "eps_paint" in table.emissivity_ir_tables
        copy = rad.MaterialTable(
            table.properties, table.face_material, table.face_active, table.emissivity_ir_tables
        )
        assert copy.emissivity_ir_tables == table.emissivity_ir_tables
        assert paint().emissivity_ir_table == "eps_paint"
        assert gmm.OpticalMaterial().emissivity_ir_table == ""


def test_a_node_of_a_submodel_keeps_its_couplings(device):
    """The geometry belongs to ROOT; a submodel node with the same number does not."""
    model = make_tmm([300.0])
    panel = model.add_submodel("panel")
    model.add_node(1, submodel=panel)
    model.add_radiative_coupling(1, SPACE, 0.25, submodel_1=panel, submodel_2=0)
    retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
    retracer.initialize()
    assert coupling(model) == pytest.approx(emissivity(300.0), rel=1e-6)
    couplings = model.radiative_couplings
    assert couplings.get_coupling_value(1, SPACE, submodel_1=panel, submodel_2=0) == 0.25
    assert couplings.get_coupling_value(1, 1, submodel_1=0, submodel_2=panel) == 0.0


def test_view_factors_written_into_a_model_with_a_submodel(device):
    # Two parallel unit plates 1 m apart, side 1 of each facing the other.
    geometry = gmm.GeometryModel("pair")
    black = gmm.OpticalMaterial("black", 1.0, 1.0)
    lower = gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    upper = gmm.Rectangle(
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.0, 1.0])
    )
    geometry.add(gmm.GeometryItem("lower", lower, one_sided(black, 1)))
    geometry.add(gmm.GeometryItem("upper", upper, one_sided(black, 2)))
    geometry.create_mesh()
    scene = rad.RadiativeScene(device, geometry.mesh_parts(), geometry.material_table())
    accumulator = rad.VfAccumulator(scene)
    scene.accumulate_vf(accumulator, rad.TraceSettings(rays_per_face=200_000, seed=3))
    numbers = geometry.mesh.node_numbers
    nodes = rad.aggregate_nodes(numbers)
    matrix = rad.aggregate_matrix(accumulator.result().vf, numbers).matrix.tocoo()

    # The plates are nodes of "panel" here: the caller gives the submodel.
    model = pcc.tmm.ThermalMathematicalModel("pair")
    panel = model.add_submodel("panel")
    model.add_nodes(np.array([1, 2]), submodel=panel)
    model.add_nodes(np.array([1, 2]))
    report = model.add_radiative_couplings(
        nodes[matrix.row], nodes[matrix.col], matrix.data, submodel_1=panel, submodel_2=panel
    )
    assert report.accepted == 1
    # Closed form for unit squares one side apart.
    a = np.sqrt(2.0)
    expected = (2.0 / np.pi) * (
        np.log(np.sqrt(4.0 / 3.0)) + 2.0 * a * np.arctan(1.0 / a) - 2.0 * np.arctan(1.0)
    )
    stored = model.radiative_couplings.get_coupling_value(1, 2, submodel_1=panel, submodel_2=panel)
    assert stored == pytest.approx(expected, rel=0.02)
    assert model.radiative_couplings.get_coupling_value(1, 2) == 0.0


@pytest.mark.parametrize("source", [pcc.parameters.Origin.USER, pcc.parameters.Origin.RADIATIVE])
def test_couplings_written_by_hand_from_a_trace(device, source):
    """A retracer replaces them only when they are written as radiative."""
    model = make_tmm([300.0])
    model.add_radiative_couplings(
        np.array([1]), np.array([SPACE]), np.array([0.123]), source=source
    )
    retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
    retracer.initialize()
    replaced = source == pcc.parameters.Origin.RADIATIVE
    assert coupling(model) == pytest.approx(emissivity(300.0) if replaced else 0.123, rel=1e-6)
    assert model.radiative_couplings.source(1, SPACE) == source


class KnowsItsThermalModel(pcc.tmm.ThermalMathematicalModel):
    thermal_model = None


def thermal_model():
    return pcc.tmm.ThermalModel("model")


def thermal_model_of_python_objects():
    model = KnowsItsThermalModel("model")
    model.thermal_model = pcc.tmm.ThermalModel("model", model, gmm.GeometryModel("geometry"))
    return model.thermal_model


def count_models():
    gc.collect()
    gc.collect()
    kinds = (pcc.tmm.ThermalModel, pcc.tmm.ThermalMathematicalModel)
    return sum(isinstance(item, kinds) for item in gc.get_objects())


@pytest.mark.parametrize("make", [thermal_model, thermal_model_of_python_objects])
class TestLifetime:
    @pytest.mark.parametrize("own_solver", [True, False])
    def test_a_dropped_model_is_freed_with_its_retracer(self, device, make, own_solver):
        def solve():
            tm = make()
            fill(tm.tmm, [300.0])
            retracer = rad.RadiativeRetracer(device, lone_plate(), tm.tmm, SPACE, options())
            retracer.initialize()
            solver = tm.solvers.steady.steady_state
            if own_solver:
                solver = solvers.steady.SteadyState(tm.tmm)
            solver.max_iterations = 100
            solver.set_retracer(retracer)
            solver.initialize()
            del retracer
            gc.collect()
            solver.solve()
            assert solver.converged
            assert solver.report().retraces > 0

        before = count_models()
        solve()
        assert count_models() == before

    def test_a_retracer_in_use_keeps_the_model(self, device, make):
        def retracer_alone():
            tm = make()
            fill(tm.tmm, [300.0])
            return rad.RadiativeRetracer(device, lone_plate(), tm.tmm, SPACE, options())

        retracer = retracer_alone()
        gc.collect()
        retracer.initialize()
        assert retracer.is_initialized()
        assert retracer.statistics().space_total == pytest.approx(emissivity(300.0), rel=1e-6)
