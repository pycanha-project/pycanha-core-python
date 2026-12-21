"""Test bindings for the radiative retracer: temperature-dependent IR emissivity.

A lone unit plate radiates from one side to space only, so its coupling to
space is its emissivity times its area, and its steady state balances the
heat it dissipates against what it emits at that emissivity.
"""

import gc
import platform
import sys
import weakref

import numpy as np
import pycanha_core as pcc
import pytest

rad = pcc.radiative
gmm = pcc.gmm
solvers = pcc.solvers

_NO_RT_DEVICE = not rad.is_available()
requires_rt = pytest.mark.skipif(
    _NO_RT_DEVICE and platform.system() == "Darwin",
    reason="no ray-tracing-capable Metal GPU (needs Apple9; macOS CI VMs are Apple5)",
)

SPACE = 1000
T_SPACE = 3.0
DISSIPATION = 200.0
# The emissivity of the paint: 0.2 at 200 K to 0.9 at 400 K, held outside.
T_LOW, T_HIGH = 200.0, 400.0
EPS_LOW, EPS_HIGH = 0.2, 0.9


def paint_emissivity(temperature):
    clamped = min(max(temperature, T_LOW), T_HIGH)
    return EPS_LOW + (EPS_HIGH - EPS_LOW) * (clamped - T_LOW) / (T_HIGH - T_LOW)


def lone_plate(table="eps_paint"):
    """A unit plate facing +z: side 1 painted and node 1, side 2 inactive."""
    paint = gmm.OpticalMaterial("paint", 0.5, 0.3)
    paint.emissivity_ir_table = table
    mesh = gmm.ThermalMesh()
    mesh.side1_optical = paint
    mesh.node1_start = 1
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    model = gmm.GeometryModel("plate")
    model.add(
        gmm.GeometryItem(
            "plate",
            gmm.Rectangle(
                np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
            ),
            mesh,
        )
    )
    return model


def plate_tmm():
    model = pcc.tmm.ThermalMathematicalModel("plate")
    plate = pcc.tmm.Node(1)
    plate.T = 300.0
    plate.C = 500.0
    plate.qi = DISSIPATION
    space = pcc.tmm.Node(SPACE)
    space.type = pcc.tmm.NodeType.BOUNDARY
    space.T = T_SPACE
    model.add_node(plate)
    model.add_node(space)
    model.parameters.add_table(
        "eps_paint",
        pcc.tmm.LookupTable1D(np.array([T_LOW, T_HIGH]), np.array([EPS_LOW, EPS_HIGH])),
    )
    return model


def few_rays():
    return rad.TraceSettings(rays_per_face=2000, seed=1)


class TestWithoutDevice:
    def test_the_table_name_of_a_material(self):
        material = gmm.OpticalMaterial("paint", 0.5, 0.3)
        assert material.emissivity_ir_table == ""
        material.emissivity_ir_table = "eps_paint"
        assert material.emissivity_ir_table == "eps_paint"
        # A plain trace keeps reading the number.
        assert material.emissivity_ir == pytest.approx(0.5)

    def test_the_material_table_carries_the_table_names(self):
        model = lone_plate()
        model.create_mesh()
        table = model.material_table()
        assert "eps_paint" in table.emissivity_ir_tables

    def test_the_solver_side(self):
        model = plate_tmm()
        steady = solvers.steady.SteadyState(model)
        assert steady.retracer is None
        steady.set_retracer(None)
        assert steady.retracer is None
        assert issubclass(rad.RadiativeRetracer, solvers.Retracer)
        assert {s.name for s in rad.PatternState} == {"LOW", "MID", "HIGH"}

    def test_a_new_report_has_no_retraces(self):
        report = solvers.steady.SteadyState(plate_tmm()).report()
        assert report.retraces == 0
        assert report.overflow_couplings == 0
        assert report.overflow_share == 0.0


@requires_rt
class TestLonePlate:
    def test_initialize_writes_the_coupling_at_the_current_temperature(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        assert not retracer.initialized
        assert retracer.space_node == SPACE
        assert retracer.pattern_states == {
            rad.PatternState.LOW,
            rad.PatternState.MID,
            rad.PatternState.HIGH,
        }
        assert retracer.retrace_dT == 0.0
        assert retracer.write_back is True
        assert retracer.trace_settings.rays_per_face == 2000

        retracer.initialize()

        assert retracer.initialized
        statistics = retracer.statistics()
        assert statistics.faces_without_node == 0
        assert statistics.initialize_traces == 4
        # No other face: everything the plate emits leaves to space.
        assert model.radiative_couplings.get_coupling_value(1, SPACE) == pytest.approx(
            paint_emissivity(300.0), rel=1e-6
        )

    def test_a_steady_state_follows_the_table(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        retracer.initialize()

        solver = solvers.steady.SteadyState(model)
        solver.set_settings(solvers.Settings(max_iterations=100, tolerance=1e-6))
        solver.set_retracer(retracer)
        assert solver.retracer is retracer
        solver.initialize()
        solver.solve()

        assert solver.converged
        report = solver.report()
        assert report.retraces > 0
        assert report.overflow_couplings == 0
        temperature = model.nodes.get_T(1)
        emitted = 5.670374419e-8 * paint_emissivity(temperature) * (temperature**4 - T_SPACE**4)
        assert emitted == pytest.approx(DISSIPATION, rel=1e-5)
        assert model.radiative_couplings.get_coupling_value(1, SPACE) == pytest.approx(
            paint_emissivity(temperature), rel=1e-5
        )

    def test_a_threshold_per_node_is_accepted(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(
            device, lone_plate(), model, SPACE, few_rays(), rad.AccumConfig(), set(), {1: 5.0}
        )
        assert retracer.retrace_dT == {1: 5.0}
        assert retracer.pattern_states == set()
        retracer.initialize()
        assert retracer.statistics().initialize_traces == 1

    def test_a_retracer_on_a_solver_of_its_thermal_model_lets_both_go(self):
        """No cycle through the model: the model, the retracer and the device are freed."""

        class Model(pcc.tmm.ThermalModel):
            pass

        class Marker:
            pass

        device = rad.Device.create()
        references = sys.getrefcount(device)
        tm = Model("plate")
        tm.marker = Marker()
        model = tm.tmm
        plate = pcc.tmm.Node(1)
        plate.T = 300.0
        plate.qi = DISSIPATION
        space = pcc.tmm.Node(SPACE)
        space.type = pcc.tmm.NodeType.BOUNDARY
        space.T = T_SPACE
        model.add_node(plate)
        model.add_node(space)
        model.parameters.add_table(
            "eps_paint",
            pcc.tmm.LookupTable1D(np.array([T_LOW, T_HIGH]), np.array([EPS_LOW, EPS_HIGH])),
        )
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        solver = tm.solvers.steady.steady_state
        solver.set_retracer(retracer)
        assert solver.retracer is retracer
        probe = weakref.ref(tm.marker)

        del tm, model, retracer, solver
        gc.collect()

        assert probe() is None
        assert sys.getrefcount(device) == references

    def test_the_sensitivity_solver_refuses_a_retracer(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        with pytest.raises(ValueError):
            solvers.sensitivity.JacobianPropagation(model).set_retracer(retracer)

    def test_only_tabled_faces_are_checked_by_default(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        assert retracer.retrace_d_emissivity == 0.0
        retracer.initialize()
        assert retracer.statistics().checked_nodes == 1

        # Without a table the couplings cannot follow the temperature.
        untabled = rad.RadiativeRetracer(device, lone_plate(table=""), plate_tmm(), SPACE, few_rays())
        untabled.initialize()
        assert untabled.statistics().checked_nodes == 0

        # None checks every node owning an active face on its temperature.
        by_temperature = rad.RadiativeRetracer(
            device, lone_plate(table=""), plate_tmm(), SPACE, few_rays(), retrace_d_emissivity=None
        )
        assert by_temperature.retrace_d_emissivity is None
        by_temperature.initialize()
        assert by_temperature.statistics().checked_nodes == 1

    def test_an_emissivity_threshold(self):
        device = rad.Device.create()
        model = plate_tmm()
        retracer = rad.RadiativeRetracer(
            device, lone_plate(), model, SPACE, few_rays(), retrace_d_emissivity=0.01
        )
        assert retracer.retrace_d_emissivity == pytest.approx(0.01)
        with pytest.raises(ValueError):
            rad.RadiativeRetracer(
                device, lone_plate(), plate_tmm(), SPACE, few_rays(), retrace_d_emissivity=-0.01
            )

    def test_a_missing_table_is_reported(self):
        device = rad.Device.create()
        model = plate_tmm()
        model.parameters.remove_table("eps_paint")
        retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, few_rays())
        with pytest.raises(ValueError):
            retracer.initialize()
