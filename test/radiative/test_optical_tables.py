"""Test bindings for temperature-dependent absorptances and rescaled absorbed loads.

Two face pairs: a paint whose solar absorptivity rises from 0.2 at 200 K to
0.9 at 400 K (traced at 0.3) and a specular floor without tables.
"""

import math

import numpy as np
import pycanha_core as pcc
import pytest

rad = pcc.radiative
gmm = pcc.gmm


def paint_alpha(temperature):
    clamped = min(max(temperature, 200.0), 400.0)
    return 0.2 + 0.7 * (clamped - 200.0) / 200.0


def parameters(alpha=(0.2, 0.9)):
    params = pcc.parameters.Parameters()
    params.add_table(
        "alpha_paint", pcc.tmm.LookupTable1D(np.array([200.0, 400.0]), np.array(alpha))
    )
    return params


def materials():
    properties = np.array(
        [[0.6, 0.0, 0.0, 0.3, 0.0, 0.0], [0.5, 0.0, 0.0, 0.2, 0.6, 0.0]], dtype=np.float32
    )
    table = rad.MaterialTable(
        properties, np.array([0, 0, 1, 1], dtype=np.int32), np.ones(4, dtype=bool)
    )
    table.absorptivity_solar_tables = ["alpha_paint", ""]
    return table


class TestOpticalTables:
    def test_the_table_name_of_a_material(self):
        material = gmm.OpticalMaterial("paint", 0.6, 0.3)
        assert material.absorptivity_solar_table == ""
        material.absorptivity_solar_table = "alpha_paint"
        assert material.absorptivity_solar_table == "alpha_paint"
        assert material.absorptivity_solar == pytest.approx(0.3)

        mesh = gmm.ThermalMesh()
        mesh.side1_optical = material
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
        model.create_mesh()
        assert "alpha_paint" in model.material_table().absorptivity_solar_tables

    def test_checks(self):
        rad.check_optical_tables(materials(), parameters())
        with pytest.raises(ValueError, match="alpha_paint"):
            rad.check_optical_tables(materials(), pcc.parameters.Parameters())
        with pytest.raises(ValueError, match="add up to at most 1"):
            table = materials()
            table.absorptivity_solar_tables = ["", "alpha_paint"]
            rad.check_optical_tables(table, parameters())

    def test_properties_at_the_temperatures(self):
        rows = rad.materials_at_temperatures(
            materials(), np.array([250.0, math.nan, 300.0, 300.0]), parameters()
        )
        assert rows.num_materials() == 4
        np.testing.assert_array_equal(rows.face_material, [0, 1, 2, 3])
        assert rows.properties[0, 3] == pytest.approx(paint_alpha(250.0), rel=1e-6)
        assert rows.properties[1, 3] == pytest.approx(0.3, rel=1e-6)
        np.testing.assert_array_equal(rows.properties[2], materials().properties[1])
        assert rows.absorptivity_solar_tables[0] == "alpha_paint"
        with pytest.raises(ValueError):
            rad.materials_at_temperatures(materials(), np.full(3, 300.0), parameters())

    def test_rescaled_absorption(self):
        traced = rad.materials_at_temperatures(materials(), np.full(4, math.nan), parameters())
        absorbed = np.array([0.3, 0.06, 0.2, 0.0])

        flat = rad.materials_at_temperatures(
            materials(), np.full(4, 320.0), parameters(alpha=(0.3, 0.3))
        )
        same = rad.rescale_absorption(absorbed, traced, flat, rad.Band.Solar)
        np.testing.assert_array_equal(same.absorbed, absorbed)
        assert same.bound == 0.0

        now = rad.materials_at_temperatures(materials(), np.full(4, 320.0), parameters())
        result = rad.rescale_absorption(absorbed, traced, now, rad.Band.Solar)
        a0, a1 = float(traced.properties[0, 3]), float(now.properties[0, 3])
        np.testing.assert_allclose(result.absorbed[:2], absorbed[:2] * a1 / a0, rtol=1e-15)
        assert result.absorbed[2] == absorbed[2]
        assert result.bound == pytest.approx(abs(a1 - a0) / a0 * absorbed[:2].sum(), rel=1e-12)

        moved = rad.materials_at_temperatures(materials(), np.full(4, math.nan), parameters())
        properties = moved.properties.copy()
        properties[2, 4] = 0.1
        moved.properties = properties
        with pytest.raises(ValueError, match="only the absorptance"):
            rad.rescale_absorption(absorbed, traced, moved, rad.Band.Solar)
