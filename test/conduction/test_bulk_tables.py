"""Bulk materials whose conductivity or specific heat follows a table."""

import numpy as np
import pytest

import pycanha_core as pcc

cond = pcc.conduction
gmm = pcc.gmm
LookupTable1D = pcc.tmm.LookupTable1D
Interpolation = pcc.tmm.InterpolationMethod
Extrapolation = pcc.tmm.ExtrapolationMethod

# k(T) = 100 + 0.2 T [W/(m K)] and cp(T) = 500 + T [J/(kg K)] on [100, 500] K.
TABLE_X = np.array([100.0, 500.0])
DENSITY = 2700.0
CONDUCTIVITY = 160.0
SPECIFIC_HEAT = 900.0
THICKNESS = 0.002
# In-plane links of a 4 x 3 plate: 3 per row (3 rows) and 4 per pair of rows.
LINKS = 3 * 3 + 4 * 2


def k_of(t):
    return 100.0 + (0.2 * t)


def cp_of(t):
    return 500.0 + t


def _plate_item(conductivity_table="", specific_heat_table=""):
    material = gmm.BulkMaterial("alu", DENSITY, CONDUCTIVITY, SPECIFIC_HEAT)
    material.conductivity_table = conductivity_table
    material.specific_heat_table = specific_heat_table
    mesh = gmm.ThermalMesh(list(np.linspace(0.0, 1.0, 5)), list(np.linspace(0.0, 1.0, 4)))
    mesh.side1_material = material
    mesh.side1_thick = THICKNESS
    mesh.node1_start = 1
    mesh.node1_step = 1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    rectangle = gmm.Rectangle(
        np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    )
    return gmm.GeometryItem("plate", rectangle, mesh)


def _plate_model(conductivity_table="", specific_heat_table="", extrapolation=Extrapolation.CONSTANT):
    model = pcc.tmm.ThermalModel("tables")
    parameters = model.tmm.parameters
    parameters.add_table(
        "k_alu", LookupTable1D(TABLE_X, k_of(TABLE_X), Interpolation.LINEAR, extrapolation)
    )
    parameters.add_table(
        "cp_alu", LookupTable1D(TABLE_X, cp_of(TABLE_X), Interpolation.LINEAR, extrapolation)
    )
    model.gmm.add(_plate_item(conductivity_table, specific_heat_table))
    return model


def _conductances(model):
    couplings = model.tmm.conductive_couplings
    pairs = [(n, n + 1) for n in range(1, 13) if n % 4 != 0] + [(n, n + 4) for n in range(1, 9)]
    return np.array([couplings.get_coupling_value(a, b) for a, b in pairs])


def _capacities(model):
    return np.array([model.tmm.nodes.get_C(n) for n in range(1, 13)])


class TestOptions:
    def test_defaults_and_keywords(self):
        options = cond.TmmBuildOptions()
        assert options.bulk_tables == cond.BulkTables.FORMULAS
        assert options.conductivity_mean == cond.ConductivityMean.ARITHMETIC
        options = cond.TmmBuildOptions(
            initial_temperature=250.0,
            bulk_tables=cond.BulkTables.NUMBERS,
            conductivity_mean=cond.ConductivityMean.INTEGRAL,
        )
        assert options.initial_temperature == 250.0
        assert options.bulk_tables == cond.BulkTables.NUMBERS
        assert options.conductivity_mean == cond.ConductivityMean.INTEGRAL
        options.bulk_tables = cond.BulkTables.FORMULAS
        assert options.bulk_tables == cond.BulkTables.FORMULAS

    def test_material_names_its_tables(self):
        material = gmm.BulkMaterial("alu", DENSITY, CONDUCTIVITY, SPECIFIC_HEAT)
        assert material.conductivity_table == ""
        assert material.specific_heat_table == ""
        material.conductivity_table = "k_alu"
        material.specific_heat_table = "cp_alu"
        assert material.conductivity_table == "k_alu"
        assert material.specific_heat_table == "cp_alu"
        # The numbers stay what every other user reads.
        assert material.conductivity == CONDUCTIVITY

    def test_diagnostic_code(self):
        code = cond.DiagnosticCode.TableFormulaSkipped
        assert cond.diagnostic_code_name(code) == "TableFormulaSkipped"


class TestTableMean:
    def test_mean_between_two_arguments(self):
        parameters = pcc.parameters.Parameters()
        parameters.add_table("k", LookupTable1D(TABLE_X, k_of(TABLE_X)))
        table = parameters.table("k")
        # Linear: the mean is the value at the middle, in either order.
        assert table.mean(200.0, 400.0) == pytest.approx(k_of(300.0))
        assert table.mean(400.0, 200.0) == pytest.approx(k_of(300.0))
        assert table.mean(250.0, 250.0) == pytest.approx(k_of(250.0))
        # Beyond the range the held end value is integrated.
        assert table.mean(500.0, 700.0) == pytest.approx(k_of(500.0))


class TestBuildWithTables:
    def test_numbers_ignore_the_tables(self):
        plain = _plate_model()
        plain.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        tabled = _plate_model("k_alu", "cp_alu")
        report = tabled.build_tmm_from_gmm(
            cond.TmmBuildOptions(initial_temperature=250.0, bulk_tables=cond.BulkTables.NUMBERS)
        )
        assert report.conductance_formulas == 0
        assert report.capacity_formulas == 0
        np.testing.assert_array_equal(_conductances(tabled), _conductances(plain))
        np.testing.assert_array_equal(_capacities(tabled), _capacities(plain))

    def test_conductances_follow_the_conductivity_table(self):
        plain = _plate_model()
        plain.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        per_unit_k = _conductances(plain) / CONDUCTIVITY

        tabled = _plate_model("k_alu")
        report = tabled.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        assert report.conductance_formulas == LINKS
        assert report.capacity_formulas == 0
        # Written at the initial temperature, then as formulas of it.
        np.testing.assert_allclose(_conductances(tabled), per_unit_k * k_of(250.0), rtol=1e-12)
        assert tabled.tmm.formulas.find("GL(1,2)") is not None
        for node in range(1, 13):
            tabled.tmm.nodes.set_T(node, 400.0)
        tabled.tmm.formulas.apply_formulas()
        np.testing.assert_allclose(_conductances(tabled), per_unit_k * k_of(400.0), rtol=1e-12)
        # The capacities keep the number.
        np.testing.assert_allclose(_capacities(tabled), _capacities(plain), rtol=1e-12)

    def test_capacities_follow_the_specific_heat_table(self):
        plain = _plate_model()
        plain.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        mass = _capacities(plain) / SPECIFIC_HEAT

        tabled = _plate_model(specific_heat_table="cp_alu")
        report = tabled.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        assert report.capacity_formulas == 12
        assert report.conductance_formulas == 0
        np.testing.assert_allclose(_capacities(tabled), mass * cp_of(250.0), rtol=1e-12)
        for node in range(1, 13):
            tabled.tmm.nodes.set_T(node, 150.0)
        tabled.tmm.formulas.apply_formulas()
        np.testing.assert_allclose(_capacities(tabled), mass * cp_of(150.0), rtol=1e-12)

    def test_integral_mean_at_one_temperature(self):
        plain = _plate_model()
        plain.build_tmm_from_gmm(cond.TmmBuildOptions(initial_temperature=250.0))
        tabled = _plate_model("k_alu")
        tabled.build_tmm_from_gmm(
            cond.TmmBuildOptions(
                initial_temperature=250.0, conductivity_mean=cond.ConductivityMean.INTEGRAL
            )
        )
        # Both nodes at one temperature: the mean is the value there.
        np.testing.assert_allclose(
            _conductances(tabled), _conductances(plain) / CONDUCTIVITY * k_of(250.0), rtol=1e-12
        )

    def test_a_table_that_extrapolates_linearly_is_refused(self):
        tabled = _plate_model("k_alu", extrapolation=Extrapolation.LINEAR)
        with pytest.raises(ValueError):
            tabled.build_tmm_from_gmm()
        # Nothing was written.
        assert tabled.tmm.nodes.num_nodes == 0


class TestPartLaws:
    def test_untabled_part_has_no_laws(self):
        part = cond.build_network_part(_plate_item(), gmm.CoordinateTransformation())
        assert part.laws == []
        assert len(part.conductance_shares) == 0
        assert len(part.capacity_shares) == 0

    def test_tabled_part_carries_its_laws_and_shares(self):
        plain = cond.build_network_part(_plate_item(), gmm.CoordinateTransformation())
        part = cond.build_network_part(
            _plate_item("k_alu", "cp_alu"), gmm.CoordinateTransformation()
        )
        kinds = [law.kind for law in part.laws]
        assert kinds[0] == cond.BulkLaw.Kind.CONSTANT
        conductivity = kinds.index(cond.BulkLaw.Kind.CONDUCTIVITY)
        specific_heat = kinds.index(cond.BulkLaw.Kind.SPECIFIC_HEAT)
        assert part.laws[conductivity].tables == ("k_alu", "")
        assert part.laws[specific_heat].tables == ("cp_alu", "")

        shares = part.conductance_shares
        assert len(shares) == LINKS
        assert not shares.weight.flags.writeable
        np.testing.assert_array_equal(shares.law, np.full(LINKS, conductivity))
        np.testing.assert_array_equal(shares.target, np.arange(LINKS))
        # Weights per unit conductivity; the arrays hold the constant shares.
        np.testing.assert_allclose(shares.weight, plain.conductance / CONDUCTIVITY, rtol=1e-12)
        np.testing.assert_array_equal(part.conductance, np.zeros(LINKS))

        capacity = part.capacity_shares
        assert len(capacity) == 12
        np.testing.assert_allclose(
            capacity.weight, plain.thermal_capacity / SPECIFIC_HEAT, rtol=1e-12
        )
