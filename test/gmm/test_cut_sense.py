"""What a cutter keeps: a hole or only what it encloses."""

import math

import numpy as np
import pycanha_core as pcc
import pytest

gmm = pcc.gmm
CutSense = gmm.CutSense

RADIUS = 0.3


def plate():
    rectangle = gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    return gmm.GeometryItem("plate", rectangle, gmm.ThermalMesh())


def cylinder(name, x=0.5, end_angle=2.0 * math.pi):
    primitive = gmm.Cylinder(
        np.array([x, 0.5, -1.0]),
        np.array([x, 0.5, 1.0]),
        np.array([x + 1.0, 0.5, -1.0]),
        RADIUS,
        0.0,
        end_angle,
    )
    return gmm.GeometryItem(name, primitive, gmm.ThermalMesh())


def area(group):
    model = gmm.GeometryModel("cut")
    model.default_mesh_options = gmm.MeshOptions(1e-5)
    model.add(group)
    model.create_mesh()
    vertices = np.asarray(model.mesh.vertices, dtype=float)
    corners = vertices[np.asarray(model.mesh.triangles)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return 0.5 * float(np.linalg.norm(normals, axis=1).sum())


def test_a_hole_is_the_default():
    group = gmm.GeometryGroupCutted("group", [plate()], [cylinder("hole")])
    assert group.cut_senses == [CutSense.KEEP_OUTSIDE]
    assert area(group) == pytest.approx(1.0 - math.pi * RADIUS**2, rel=1e-3)


def test_keeping_the_inside():
    group = gmm.GeometryGroupCutted(
        "group", [plate()], [cylinder("disc")], cut_senses=[CutSense.KEEP_INSIDE]
    )
    assert group.cut_senses == [CutSense.KEEP_INSIDE]
    # The circle is cut as a polygon of 64 sides.
    assert area(group) == pytest.approx(math.pi * RADIUS**2, rel=2e-3)


def test_both_senses_in_any_order():
    # Two circles of radius r whose centres are d apart share a lens.
    distance = 0.2
    lens = 2.0 * RADIUS**2 * math.acos(distance / (2.0 * RADIUS)) - 0.5 * distance * math.sqrt(
        4.0 * RADIUS**2 - distance**2
    )
    expected = math.pi * RADIUS**2 - lens
    keeper_first = gmm.GeometryGroupCutted("group", [plate()], [])
    keeper_first.cut_with(cylinder("keeper"), CutSense.KEEP_INSIDE)
    keeper_first.cut_with(cylinder("hole", x=0.5 + distance))
    hole_first = gmm.GeometryGroupCutted("group", [plate()], [cylinder("hole", x=0.5 + distance)])
    hole_first.cut_with(cylinder("keeper"), sense=CutSense.KEEP_INSIDE)
    assert keeper_first.cut_senses == [CutSense.KEEP_INSIDE, CutSense.KEEP_OUTSIDE]
    assert hole_first.cut_senses == [CutSense.KEEP_OUTSIDE, CutSense.KEEP_INSIDE]
    assert area(keeper_first) == pytest.approx(expected, rel=2e-3)
    assert area(hole_first) == pytest.approx(expected, rel=2e-3)


def test_one_sense_per_cutter():
    with pytest.raises(ValueError):
        gmm.GeometryGroupCutted(
            "group", [plate()], [cylinder("a")], cut_senses=[CutSense.KEEP_INSIDE] * 2
        )


def test_an_open_cutter_is_refused_when_the_group_is_made():
    half = cylinder("half", end_angle=math.pi)
    assert gmm.is_closed_solid(half.primitive) is False
    assert gmm.is_closed_solid(cylinder("full").primitive) is True
    with pytest.raises(ValueError, match="closed solid"):
        gmm.GeometryGroupCutted("group", [plate()], [half])
    group = gmm.GeometryGroupCutted("group", [plate()], [])
    with pytest.raises(ValueError, match="closed solid"):
        group.cut_with(half)
