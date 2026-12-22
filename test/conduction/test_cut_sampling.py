"""Parity options for cut face pairs: areas and links measured on sample grids."""

import numpy as np
import pytest

import pycanha_core as pcc

cond = pcc.conduction
gmm = pcc.gmm

THICKNESS = 1e-3


def _strip_model(keep_x):
    """One face pair of a unit plate that keeps x < keep_x; unit density,
    specific heat and conductivity, a 1 mm sheet."""
    mesh = gmm.ThermalMesh([0.0, 1.0], [0.0, 1.0])
    mesh.side1_material = gmm.BulkMaterial("unit", 1.0, 1.0, 1.0)
    mesh.side1_thick = THICKNESS
    mesh.node1_start = 1
    mesh.node1_step = 1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    plate = gmm.GeometryItem(
        "plate",
        gmm.Rectangle(
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        mesh,
    )
    width = 2.0 - keep_x
    cutter = gmm.GeometryItem(
        "cutter",
        gmm.Cube(
            np.array([keep_x + width / 2.0, 0.5, 0.0]), np.array([width, 3.0, 1.0])
        ),
        gmm.ThermalMesh(),
    )
    model = pcc.tmm.ThermalModel("strip")
    model.gmm.add(gmm.GeometryGroupCutted("strip", [plate], [cutter]))
    return model


def test_the_option_defaults_to_exact():
    assert cond.TmmBuildOptions().cut_area_samples == 0
    assert cond.TmmBuildOptions(cut_area_samples=128).cut_area_samples == 128


def test_sampled_area_counts_the_kept_centres():
    # On a 128 grid the centres below x = 0.35 are the first 45 columns.
    options = cond.TmmBuildOptions(cut_area_samples=128)
    model = _strip_model(0.35)
    model.build_tmm_from_gmm(options)
    cond.assign_node_areas(model, options)
    assert model.tmm.nodes.get_C(1) == pytest.approx(THICKNESS * 45 / 128, rel=1e-12)
    assert model.tmm.nodes.get_a(1) == pytest.approx(45 / 128, rel=1e-12)
    cond.assign_node_areas(model)
    assert model.tmm.nodes.get_a(1) == pytest.approx(0.35, rel=1e-9)
