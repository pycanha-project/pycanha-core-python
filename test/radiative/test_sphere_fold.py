"""Tests for the distant-sphere fold of pycanha_core.radiative (CPU only, every platform)."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import pycanha_core as pcc

rad = pcc.radiative

RADIUS = 6.4e6
DISTANCE = 7.1e6


def _lat_long(longitudes, latitudes, side):
    """Cells of equal steps in longitude and in the sine of latitude, side^2 samples each."""
    per_cell = side * side
    d_lon, d_z = 2.0 * np.pi / longitudes, 2.0 / latitudes
    offsets = (np.arange(side) + 0.5) / side
    lat, lon, a, b = np.meshgrid(
        np.arange(latitudes), np.arange(longitudes), offsets, offsets, indexing="ij"
    )
    z = -1.0 + d_z * (lat + a)
    phi = d_lon * (lon + b)
    rho = np.sqrt(1.0 - z * z)
    directions = np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=-1).reshape(-1, 3)
    weight = d_lon * d_z / per_cell
    count = directions.shape[0]
    share = np.full(count, 1.0 / per_cell)
    radius = np.full(count, 2.0 * np.arcsin(np.sqrt(weight / (4.0 * np.pi))))
    cell = (lat * longitudes + lon).reshape(-1).astype(np.int32)
    return directions, share, radius, cell, weight


def _plate_map(directions, cell, weight, n_cells, normal):
    """One row: a black plate facing `normal`, (1 / pi) * sum of weight * max(0, cos) per cell."""
    per_sample = weight * np.clip(directions @ np.asarray(normal), 0.0, None) / np.pi
    return csr_matrix(np.bincount(cell, per_sample, minlength=n_cells)[None, :])


def _samples(longitudes=72, latitudes=36, side=2):
    directions, share, radius, cell, weight = _lat_long(longitudes, latitudes, side)
    samples = rad.DirectionSamples(directions, share, radius, cell)
    return samples, directions, cell, weight, longitudes * latitudes


def test_direction_samples_round_trip():
    samples, directions, cell, _, _ = _samples(12, 6, 1)
    np.testing.assert_array_equal(np.asarray(samples.directions), directions)
    np.testing.assert_array_equal(np.asarray(samples.cell), cell)
    assert np.asarray(samples.share).shape == (72,)


def test_plate_facing_the_sphere_sees_r_over_d_squared():
    samples, directions, cell, weight, n_cells = _samples(180, 90, 2)
    plate = _plate_map(directions, cell, weight, n_cells, (0.0, 0.0, -1.0))
    centres = np.array([[0.0, 0.0, -DISTANCE]])
    result = rad.fold_distant_sphere(samples, centres, np.array([[0.0, 0.0, 1.0]]), RADIUS, plate, plate)
    emitted, reflected = np.asarray(result.emitted), np.asarray(result.reflected)
    assert emitted.shape == (1, 1)
    assert emitted[0, 0] == pytest.approx((RADIUS / DISTANCE) ** 2, rel=1e-3)
    assert 0.0 < reflected[0, 0] < emitted[0, 0]


def test_the_night_side_reflects_nothing():
    samples, directions, cell, weight, n_cells = _samples()
    plate = _plate_map(directions, cell, weight, n_cells, (0.0, 0.0, -1.0))
    result = rad.fold_distant_sphere(
        samples, np.array([[0.0, 0.0, -DISTANCE]]), np.array([[0.0, 0.0, -1.0]]), RADIUS, plate, plate
    )
    assert np.asarray(result.emitted)[0, 0] > 0.0
    assert np.asarray(result.reflected)[0, 0] == 0.0


def test_a_shared_view_gives_each_position_what_it_gives_alone():
    samples, directions, cell, weight, n_cells = _samples(72, 36, 3)
    plate = _plate_map(directions, cell, weight, n_cells, np.array([0.2, 0.1, -1.0]) / np.sqrt(1.05))
    count = 20
    angle = 2.0 * np.pi * np.arange(count) / count
    sun = np.column_stack([np.cos(angle), np.full(count, 0.4), np.sin(angle)])
    sun /= np.linalg.norm(sun, axis=1, keepdims=True)
    centres = np.tile([1.0e5, -2.0e5, -DISTANCE], (count, 1))
    together = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
    for p in range(count):
        alone = rad.fold_distant_sphere(samples, centres[p : p + 1], sun[p : p + 1], RADIUS, plate, plate)
        scale = np.asarray(alone.emitted)[0, 0]
        assert np.asarray(together.emitted)[p, 0] == pytest.approx(scale, rel=1e-15)
        assert abs(np.asarray(together.reflected)[p, 0] - np.asarray(alone.reflected)[0, 0]) <= 1e-12 * scale


def test_the_fold_does_not_depend_on_the_threads():
    samples, directions, cell, weight, n_cells = _samples()
    plate = _plate_map(directions, cell, weight, n_cells, (1.0, 0.0, 0.0))
    angle = 2.0 * np.pi * np.arange(40) / 40
    centres = np.column_stack([DISTANCE * np.cos(angle), DISTANCE * np.sin(angle), np.full(40, 1.0e6)])
    sun = np.tile([0.0, 0.6, 0.8], (40, 1))
    try:
        pcc.set_application_threads(1)
        one = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
        pcc.set_application_threads(0)
        many = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
    finally:
        pcc.set_application_threads(0)
    np.testing.assert_array_equal(np.asarray(one.emitted), np.asarray(many.emitted))
    np.testing.assert_array_equal(np.asarray(one.reflected), np.asarray(many.reflected))
    assert np.asarray(one.emitted).max() > 0.0


def test_one_band_and_argument_errors():
    samples, directions, cell, weight, n_cells = _samples(12, 6, 1)
    plate = _plate_map(directions, cell, weight, n_cells, (0.0, 0.0, -1.0))
    centres = np.array([[0.0, 0.0, -DISTANCE], [0.0, 0.0, -2.0 * DISTANCE]])
    sun = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    ir_only = rad.fold_distant_sphere(samples, centres, sun, RADIUS, emitted_map=plate)
    assert np.asarray(ir_only.emitted).shape == (2, 1)
    assert np.asarray(ir_only.reflected).size == 0
    assert np.asarray(ir_only.emitted)[1, 0] < np.asarray(ir_only.emitted)[0, 0]
    with pytest.raises(ValueError):
        rad.fold_distant_sphere(samples, centres, sun[:1], RADIUS, plate, plate)
    with pytest.raises(ValueError):
        rad.fold_distant_sphere(samples, centres, sun, 0.0, plate, plate)
    with pytest.raises(ValueError):
        rad.fold_distant_sphere(samples, centres, sun, RADIUS, csr_matrix((1, 10)), None)
    unordered = rad.DirectionSamples(directions, np.full(72, 1.0), np.full(72, 0.1), cell[::-1].copy())
    with pytest.raises(ValueError):
        rad.fold_distant_sphere(unordered, centres, sun, RADIUS, plate, plate)


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("centre", np.nan),
        ("centre", np.inf),
        ("sun", np.nan),
        ("inside", 0.5),
        ("surface", 1.0),
        ("planet centre", 0.0),
        ("long sun", 2.0),
        ("no sun", 0.0),
    ],
)
def test_positions_the_fold_cannot_use_are_refused(where, value):
    samples, directions, cell, weight, n_cells = _samples(12, 6, 1)
    plate = _plate_map(directions, cell, weight, n_cells, (0.0, 0.0, -1.0))
    centres = np.array([[0.0, 0.0, -DISTANCE], [1.0e5, 0.0, -DISTANCE]])
    sun = np.array([[0.0, 0.0, 1.0], [0.0, 0.6, 0.8]])
    rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
    if where == "centre":
        centres[1, 0] = value
    elif where == "sun":
        sun[1, 2] = value
    elif where in ("inside", "surface", "planet centre"):
        centres[1] = [0.0, 0.0, -value * RADIUS]
    else:
        sun[0] *= value
    with pytest.raises(ValueError):
        rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)


def test_each_band_has_the_rows_of_its_own_map():
    samples, directions, cell, weight, n_cells = _samples(36, 18, 2)
    plate = _plate_map(directions, cell, weight, n_cells, np.array([0.3, 0.0, -1.0]) / np.sqrt(1.09))
    two_rows = csr_matrix(np.vstack([plate.toarray(), 2.0 * plate.toarray()]))
    centres = np.array([[0.0, 0.0, -DISTANCE], [1.0e6, 0.0, -DISTANCE]])
    sun = np.array([[0.6, 0.0, 0.8], [0.0, 0.6, 0.8]])
    one = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
    two = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, two_rows)
    assert np.asarray(two.emitted).shape == (2, 1)
    assert np.asarray(two.reflected).shape == (2, 2)
    np.testing.assert_array_equal(np.asarray(two.reflected)[:, 1], 2.0 * np.asarray(one.reflected)[:, 0])


def test_the_maps_are_read_in_place_and_the_results_scaled_in_place():
    samples, directions, cell, weight, n_cells = _samples(12, 6, 1)
    plate = _plate_map(directions, cell, weight, n_cells, (0.0, 0.0, -1.0))
    centres = np.array([[0.0, 0.0, -DISTANCE]])
    sun = np.array([[0.0, 0.0, 1.0]])
    result = rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate, plate)
    emitted = np.asarray(result.emitted)
    assert np.shares_memory(emitted, np.asarray(result.emitted))
    before = emitted[0, 0]
    emitted *= 3.0
    assert np.asarray(result.emitted)[0, 0] == 3.0 * before
    # only the arrays of a csr_matrix of float64 values and int32 indices are read in place
    wide = plate.copy()
    wide.indices, wide.indptr = wide.indices.astype(np.int64), wide.indptr.astype(np.int64)
    with pytest.raises(TypeError):
        rad.fold_distant_sphere(samples, centres, sun, RADIUS, wide, None)
    with pytest.raises(TypeError):
        rad.fold_distant_sphere(samples, centres, sun, RADIUS, plate.astype(np.float32), None)
