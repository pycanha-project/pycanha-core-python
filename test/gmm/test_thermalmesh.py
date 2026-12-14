"""Tests for the 0.15 ThermalMesh value class."""

import numpy as np
import pytest

import pycanha_core as pcc

gmm = pcc.gmm


class TestThermalMesh:
    def test_default(self):
        mesh = gmm.ThermalMesh()
        assert mesh.is_valid() is True
        # Default unit square = one face pair.
        assert mesh.num_face_pairs == 1

    def test_uv_cuts(self):
        mesh = gmm.ThermalMesh()
        mesh.dir1_mesh = [0.0, 0.5, 1.0]
        mesh.dir2_mesh = [0.0, 1.0]
        assert list(mesh.dir1_mesh) == pytest.approx([0.0, 0.5, 1.0])
        assert mesh.num_face_pairs == 2

    def test_ctor_from_cuts(self):
        mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
        assert mesh.num_face_pairs == 4

    def test_per_side_properties(self):
        mesh = gmm.ThermalMesh()
        mesh.side2_thick = 1.0e-3
        mesh.side1_color = gmm.Color(255, 0, 0)
        assert mesh.side2_thick == pytest.approx(1.0e-3)
        assert mesh.side1_color.red == 255

    def test_a_face_side_takes_its_own_optical(self):
        paint = gmm.OpticalMaterial("paint", 0.8, 0.3)
        mirror = gmm.OpticalMaterial("mirror", 0.05, 0.1)
        mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
        mesh.side1_optical = paint
        mesh.set_face_optical(3, 1, mirror)
        assert mesh.num_face_opticals == 1
        assert mesh.get_face_optical(3, 1).name == "mirror"
        assert mesh.get_face_optical(2, 1).name == "paint"
        assert mesh.get_face_optical(3, 2) is None
        with pytest.raises(ValueError):
            mesh.set_face_optical(4, 1, mirror)
        mesh.set_face_optical(3, 1, None)
        assert mesh.num_face_opticals == 0

    def test_activity_defaults_to_both_in_both_physics(self):
        mesh = gmm.ThermalMesh()
        assert mesh.radiative_active_side == gmm.ActiveSide.BOTH
        assert mesh.conductive_active_side == gmm.ActiveSide.BOTH
        assert mesh.is_radiative_active(1) is True
        assert mesh.is_conductive_active(2) is True
        assert mesh.is_side_active(1) is True

    def test_activity_selectors_are_independent(self):
        """The two ESATAN states a single selector could not express."""
        mesh = gmm.ThermalMesh()
        mesh.radiative_active_side = gmm.ActiveSide.SIDE1
        mesh.conductive_active_side = gmm.ActiveSide.SIDE2

        assert mesh.is_radiative_active(1) is True
        assert mesh.is_conductive_active(1) is False
        assert mesh.is_radiative_active(2) is False
        assert mesh.is_conductive_active(2) is True
        assert mesh.is_side_active(1) is True
        assert mesh.is_side_active(2) is True

    def test_activity_none_deactivates_both_sides(self):
        mesh = gmm.ThermalMesh()
        mesh.radiative_active_side = gmm.ActiveSide.NONE
        mesh.conductive_active_side = gmm.ActiveSide.NONE
        assert mesh.is_side_active(1) is False
        assert mesh.is_side_active(2) is False

    def test_activity_rejects_an_invalid_side(self):
        mesh = gmm.ThermalMesh()
        with pytest.raises(ValueError):
            mesh.is_radiative_active(0)

    def test_materials_nullable_and_shared(self):
        mesh = gmm.ThermalMesh()
        assert mesh.side1_material is None
        alu = gmm.BulkMaterial("alu", 2700.0, 167.0, 896.0)
        mesh.side1_material = alu
        mesh.side2_material = alu
        assert mesh.side1_material is not None
        assert mesh.side1_material.name == "alu"

    def test_node_assignment(self):
        mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
        # Defaults: unassigned.
        assert mesh.node1_start == -1
        mesh.node1_start = 100
        mesh.node1_step = 1
        assert mesh.node_of(0, 0, 1) == 100
        assert mesh.node_of(1, 0, 1) == 101

    def test_node_steps_per_direction(self):
        mesh = gmm.ThermalMesh([0.0, 0.25, 0.5, 1.0], [0.0, 0.5, 1.0])
        mesh.node1_start = 100
        mesh.node1_step = 1
        # Unset, the direction-2 step numbers the faces consecutively.
        assert mesh.node1_dir2_step is None
        assert mesh.node_step(1, 1) == 1
        assert mesh.node_step(2, 1) == 3
        assert mesh.node_of(0, 1, 1) == 103

        # Separate steps, zero along direction 1 and negative on side 2.
        mesh.node1_dir2_step = 10
        mesh.node2_start = 500
        mesh.node2_step = 0
        mesh.node2_dir2_step = -100
        assert mesh.node1_dir2_step == 10
        for j in range(2):
            for i in range(3):
                assert mesh.node_of(i, j, 1) == 100 + i + 10 * j
                assert mesh.node_of(i, j, 2) == 500 - 100 * j

        mesh.node1_dir2_step = None
        assert mesh.node_of(0, 1, 1) == 103
        with pytest.raises(ValueError):
            mesh.node_step(3, 1)
