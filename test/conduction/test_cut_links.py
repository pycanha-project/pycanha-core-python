"""In-plane conductors between the face pairs a cut leaves in part."""

import numpy as np
import pytest

import pycanha_core as pcc

cond = pcc.conduction
gmm = pcc.gmm

# Conductivity 1 W/(m K) and a 1 mm sheet: a conductance reads as 1e-3 times
# the shape factor.
THICKNESS = 1e-3


def _trimmed_plate_model():
    """A 1.0 x 0.8 m plate in the x-z plane, 4 x 4 face pairs numbered from
    101, that loses everything above z = 0.35: the first row of face pairs
    stays whole, the second keeps 0.15 of its 0.2 m, the other two go."""
    mesh = gmm.ThermalMesh(list(np.linspace(0.0, 1.0, 5)), list(np.linspace(0.0, 1.0, 5)))
    mesh.side1_material = gmm.BulkMaterial("unit", 1.0, 1.0, 1.0)
    mesh.side1_thick = THICKNESS
    mesh.node1_start = 101
    mesh.node1_step = 1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    plate = gmm.GeometryItem(
        "plate",
        gmm.Rectangle(
            np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.8])
        ),
        mesh,
    )
    cutter = gmm.GeometryItem(
        "cutter", gmm.Cube(np.array([0.5, 0.0, 1.35]), np.array([3.0, 3.0, 2.0])), gmm.ThermalMesh()
    )
    model = pcc.tmm.ThermalModel("trimmed")
    model.gmm.add(gmm.GeometryGroupCutted("trimmed", [plate], [cutter]))
    return model


def _pairs(model):
    node_1, node_2, _ = model.tmm.conductive_couplings.to_arrays()
    return {(min(a, b), max(a, b)) for a, b in zip(node_1.tolist(), node_2.tolist())}


def test_the_option_is_off_by_default():
    options = cond.TmmBuildOptions()
    assert options.cut_face_pair_links is False
    assert cond.TmmBuildOptions(cut_face_pair_links=True).cut_face_pair_links is True
    options.cut_face_pair_links = True
    assert options.cut_face_pair_links is True


def test_by_default_the_links_of_cut_face_pairs_go():
    model = _trimmed_plate_model()
    report = model.build_tmm_from_gmm()
    assert report.face_pairs_cut == 4
    assert report.face_pairs_removed == 8
    # Three along the cut row and four from it to the whole row.
    assert report.links_removed == 7
    assert report.links_trimmed == 0
    couplings = model.tmm.conductive_couplings
    assert couplings.get_coupling_value(101, 102) == pytest.approx(THICKNESS * 0.2 / 0.25)
    # Only the whole row keeps its links.
    assert _pairs(model) == {(101, 102), (102, 103), (103, 104)}


def test_kept_links_are_those_of_the_finer_grid():
    model = _trimmed_plate_model()
    report = model.build_tmm_from_gmm(cond.TmmBuildOptions(cut_face_pair_links=True))
    assert report.links_trimmed == 7
    assert report.links_removed == 0
    assert len(_pairs(model)) == 3 + 7
    couplings = model.tmm.conductive_couplings
    # What is left of a face pair is a rectangle: shared edge over the
    # distance between the centres.
    assert couplings.get_coupling_value(101, 102) == pytest.approx(THICKNESS * 0.2 / 0.25)
    assert couplings.get_coupling_value(101, 105) == pytest.approx(THICKNESS * 0.25 / 0.175)
    assert couplings.get_coupling_value(105, 106) == pytest.approx(THICKNESS * 0.15 / 0.25)
