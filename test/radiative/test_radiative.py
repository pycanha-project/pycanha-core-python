"""Tests for the pycanha_core.radiative bindings.

The kernel end-to-ends (view factors, exchange, solar) run on EVERY platform
where the raytracer is built (hardware GPU or software lavapipe) and are
expected to succeed — a missing or broken device is a real failure, not a skip.
The only exception is a macOS host without a ray-tracing-capable Metal GPU (the
backend needs GPU family Apple9, e.g. M3/M4). GitHub's macOS runners are VMs
whose paravirtual GPU is Apple5 and there is no software Metal driver like
lavapipe, so there the GPU-dependent classes are skipped (and
``is_available()`` returns False). On an Apple9 Mac they run and must pass.

The Gebhart and aggregation services are pure CPU and are tested everywhere.

Every sparse result crosses as a scipy.sparse.csr_matrix, and every sparse
argument accepts one. Matrix results hold the UPPER TRIANGLE of the symmetric,
extensive quantity (G = A_i F_ij for view factors), so a test that builds an
input by hand builds it in that form.
"""

import platform

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import pycanha_core as pcc

rad = pcc.radiative
gmm = pcc.gmm

# macOS VMs (CI runners) expose no ray-tracing-capable Metal GPU, so the
# raytracer is built but has no device there. Everywhere else, including Apple9
# Macs, a device must exist and the end-to-ends must work.
_NO_METAL_RT_DEVICE = platform.system() == "Darwin" and not rad.is_available()


def _densify(sparse):
    """Materialize a scipy sparse matrix as a dense numpy array."""
    return np.asarray(sparse.todense())


def _csr(dense):
    """Build the csr_matrix a binding argument expects from a dense list."""
    return csr_matrix(np.asarray(dense, dtype=np.float64))


class TestModuleSurface:
    def test_is_available_returns_bool(self):
        assert isinstance(rad.is_available(), bool)

    def test_enumerate_devices_returns_list(self):
        devices = rad.enumerate_devices()
        assert isinstance(devices, list)
        for info in devices:
            assert isinstance(info.name, str)
            assert isinstance(info.ray_tracing, bool)
            assert isinstance(info.index, int)

    def test_enums_present(self):
        assert rad.PartKind.Spacecraft != rad.PartKind.CelestialBody
        assert rad.PartKind.Articulated is not None
        assert rad.Band.IR != rad.Band.Solar
        assert rad.AccumLayout.Dense != rad.AccumLayout.Tiled
        # NONE rather than None: the C++ enumerator's name is a Python keyword.
        assert rad.TriangulationMode.NONE != rad.TriangulationMode.RayDensity
        assert rad.TriangulationMode.ConstrainedLeastSquares is not None

    def test_virtual_bucket_column_constants(self):
        # Every matrix result appends these columns after the real faces.
        assert rad.num_virtual_columns == 3
        offsets = {
            rad.space_column_offset,
            rad.inactive_column_offset,
            rad.lost_column_offset,
        }
        assert offsets == {0, 1, 2}


class TestValueTypes:
    def test_trace_settings_defaults(self):
        s = rad.TraceSettings()
        assert s.rays_per_face == 10_000
        assert s.seed == 0
        assert s.max_bounces >= 64
        assert s.normal_emission is False

    def test_trace_settings_keyword_defaults_are_the_core_defaults(self):
        default = rad.TraceSettings()
        s = rad.TraceSettings(seed=5)
        assert s.seed == 5
        # Every public field, so a field added later is covered too.
        fields = [
            name
            for name in dir(default)
            if not name.startswith("_") and not callable(getattr(default, name))
        ]
        assert "rays_per_face" in fields
        for name in fields:
            if name != "seed":
                assert getattr(s, name) == getattr(default, name), name

    def test_trace_settings_kwargs(self):
        s = rad.TraceSettings(rays_per_face=500, seed=7, max_bounces=8)
        assert s.rays_per_face == 500
        assert s.seed == 7
        assert s.max_bounces == 8
        s.seed = 9
        assert s.seed == 9

    def test_trace_settings_normal_emission(self):
        s = rad.TraceSettings(rays_per_face=64, normal_emission=True)
        assert s.normal_emission is True
        s.normal_emission = False
        assert s.normal_emission is False

    def test_trace_settings_robust_offset(self):
        assert rad.TraceSettings().robust_offset is False
        s = rad.TraceSettings(rays_per_face=64, robust_offset=True)
        assert s.robust_offset is True
        s.robust_offset = False
        assert s.robust_offset is False

    def test_trace_settings_solar_source(self):
        assert rad.TraceSettings().solar_source == rad.SolarSource.FaceSamples
        s = rad.TraceSettings(rays_per_face=1 << 20, solar_source=rad.SolarSource.SunPlane)
        assert s.solar_source == rad.SolarSource.SunPlane
        s.solar_source = rad.SolarSource.FaceSamples
        assert s.solar_source == rad.SolarSource.FaceSamples

    def test_trace_settings_sun_grid_and_solar_diffuse(self):
        assert rad.TraceSettings().solar_diffuse == rad.SolarDiffuse.Trace
        s = rad.TraceSettings(
            rays_per_face=1 << 20,
            solar_source=rad.SolarSource.SunGrid,
            solar_diffuse=rad.SolarDiffuse.Tally,
        )
        assert s.solar_source == rad.SolarSource.SunGrid
        assert s.solar_diffuse == rad.SolarDiffuse.Tally
        s.solar_diffuse = rad.SolarDiffuse.Trace
        assert s.solar_diffuse == rad.SolarDiffuse.Trace

    def test_solar_state(self):
        sun = rad.SolarState(np.array([0.0, 0.0, -1.0]), 1361.0)
        np.testing.assert_allclose(np.asarray(sun.direction), [0.0, 0.0, -1.0])
        assert sun.irradiance == 1361.0
        sun.irradiance = 1322.0
        assert sun.irradiance == 1322.0

    def test_accum_config(self):
        c = rad.AccumConfig(layout=rad.AccumLayout.Tiled, tile_rows=64)
        assert c.layout == rad.AccumLayout.Tiled
        assert c.tile_rows == 64
        # The default triangulation travels with a default-built config.
        assert c.triangulation.mode == rad.TriangulationMode.RayDensity

    def test_triangulation_config_defaults(self):
        t = rad.TriangulationConfig()
        assert t.mode == rad.TriangulationMode.RayDensity
        assert t.exponent == pytest.approx(0.4)
        assert t.keep_full_matrix is False
        assert t.area_weights is False

    def test_triangulation_config_travels_into_accum_config(self):
        t = rad.TriangulationConfig(
            mode=rad.TriangulationMode.ConstrainedLeastSquares,
            keep_full_matrix=True,
            area_weights=True,
        )
        c = rad.AccumConfig(triangulation=t)
        assert c.triangulation.mode == rad.TriangulationMode.ConstrainedLeastSquares
        assert c.triangulation.keep_full_matrix is True
        assert c.triangulation.area_weights is True
        c.triangulation = rad.TriangulationConfig(exponent=1.0)
        assert c.triangulation.exponent == pytest.approx(1.0)

    def test_material_table_roundtrip(self):
        props = np.array([[0.9, 0.0, 0.0, 0.2, 0.0, 0.0]], dtype=np.float32)
        face_material = np.array([0, 0, -1], dtype=np.int32)
        face_active = np.array([True, True, False], dtype=bool)
        table = rad.MaterialTable(props, face_material, face_active)
        assert table.num_materials() == 1
        assert table.num_faces() == 3
        np.testing.assert_array_equal(np.asarray(table.face_material), face_material)
        np.testing.assert_array_equal(np.asarray(table.face_active), face_active)


class TestAggregation:
    def test_aggregate_nodes_sorted_unique_without_no_node(self):
        node_numbers = np.array([20, -1, 10, 20, -1, 10], dtype=np.int32)
        nodes = np.asarray(rad.aggregate_nodes(node_numbers))
        np.testing.assert_array_equal(nodes, [10, 20])

    def test_aggregate_matrix_sums_the_extensive_entries(self):
        # 2 faces on nodes 10 and 20, coupled by G(0,1) = 1.0 (m^2). The
        # reduction is a plain sum: the stored value is already extensive, so
        # there is no area weighting to apply.
        face_matrix = _csr([[0.0, 1.0], [0.0, 0.0]])
        node_numbers = np.array([10, 20], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, node_numbers)
        np.testing.assert_allclose(
            _densify(out.matrix), [[0.0, 1.0], [0.0, 0.0]]
        )
        assert out.intra_node_total == 0.0

    def test_aggregate_matrix_merges_faces_of_same_node(self):
        # Faces 0 and 1 are both node 10, face 2 is node 20.
        face_matrix = _csr(
            [
                [0.0, 0.0, 0.3],
                [0.0, 0.0, 0.7],
                [0.0, 0.0, 0.0],
            ]
        )
        node_numbers = np.array([10, 10, 20], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, node_numbers)
        # node 10 -> row 0, node 20 -> row 1: 0.3 + 0.7 lands on (0, 1).
        np.testing.assert_allclose(
            _densify(out.matrix), [[0.0, 1.0], [0.0, 0.0]]
        )

    def test_aggregate_matrix_reports_the_intra_node_couplings_it_drops(self):
        # G(0,1) couples two faces of the SAME node: a node is isothermal, so
        # that exchange transports no heat and has no slot in the network.
        face_matrix = _csr(
            [
                [0.0, 0.25, 0.3],
                [0.0, 0.00, 0.7],
                [0.0, 0.00, 0.0],
            ]
        )
        node_numbers = np.array([10, 10, 20], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, node_numbers)
        np.testing.assert_allclose(
            _densify(out.matrix), [[0.0, 1.0], [0.0, 0.0]]
        )
        assert out.intra_node_total == pytest.approx(0.25)

    def test_aggregate_matrix_canonicalises_into_the_upper_triangle(self):
        # Node numbers are assigned independently of slot numbering, so the
        # face pair (0, 1) lands on the node pair (1, 0) and has to be flipped.
        face_matrix = _csr([[0.0, 1.0], [0.0, 0.0]])
        node_numbers = np.array([20, 10], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, node_numbers)
        # Rows/cols are [10, 20]: the entry must land above the diagonal.
        np.testing.assert_allclose(
            _densify(out.matrix), [[0.0, 1.0], [0.0, 0.0]]
        )

    def test_aggregate_flux(self):
        face_flux = np.array([100.0, 200.0], dtype=np.float64)
        node_numbers = np.array([10, 20], dtype=np.int32)
        face_areas = np.array([2.0, 3.0], dtype=np.float64)
        node_flux = np.asarray(
            rad.aggregate_flux(face_flux, node_numbers, face_areas)
        )
        # W per node = flux * area: [100*2, 200*3].
        np.testing.assert_allclose(node_flux, [200.0, 600.0])

    def test_aggregate_matrix_row_col_maps_bucket_to_a_node(self):
        # 2 face rows, 2 face columns + the 3 virtual bucket columns. Row 0
        # couples to face 1 and to space; row 1 only to space.
        space_col = 2 + rad.space_column_offset
        dense = np.zeros((2, 5))
        dense[0, 1] = 1.0
        dense[0, space_col] = 0.5
        dense[1, space_col] = 0.6
        face_matrix = csr_matrix(dense)

        row_nodes = np.array([10, 20], dtype=np.int32)
        # Space maps to node 99; the inactive/lost buckets are dropped.
        col_nodes = np.array([10, 20, 99, -1, -1], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, row_nodes, col_nodes)
        assert out.matrix.shape == (2, 3)  # rows [10, 20], cols [10, 20, 99]
        # Two independent label sets: every entry stays where it lands, with
        # no triangle to canonicalise into.
        np.testing.assert_allclose(
            _densify(out.matrix),
            [[0.0, 1.0, 0.5], [0.0, 0.0, 0.6]],
        )
        assert out.intra_node_total == 0.0

    def test_aggregate_matrix_plain_overload_drops_buckets(self):
        space_col = 2 + rad.space_column_offset
        dense = np.zeros((2, 5))
        dense[0, 1] = 1.0
        dense[0, space_col] = 0.5
        dense[1, space_col] = 1.0
        face_matrix = csr_matrix(dense)
        node_numbers = np.array([10, 20], dtype=np.int32)

        out = rad.aggregate_matrix(face_matrix, node_numbers)
        assert out.matrix.shape == (2, 2)
        np.testing.assert_allclose(
            _densify(out.matrix), [[0.0, 1.0], [0.0, 0.0]]
        )


class TestCouplingCutoff:
    """The coupling cut-off on CPU matrices: no GPU involved."""

    # Four faces in the layout of a result: columns 4, 5 and 6 are the space,
    # inactive and lost buckets. The face sums of the couplings to other
    # faces are 7, 12.5, 5.5 and 14, so a quarter of each is exact.
    _FOUR_FACES = (
        (1.0, 4.0, 1.0, 2.0, 2.0, 0.0, 0.0),
        (0.0, 0.0, 0.5, 8.0, 0.0, 0.0, 0.25),
        (0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    )

    def test_defaults_are_off(self):
        cutoff = rad.CouplingCutoff()
        assert cutoff.fraction == 0.0
        assert cutoff.limit == rad.CutoffLimit.AtMost
        assert cutoff.pair_rule == rad.CutoffPairRule.EitherFace
        assert cutoff.remainder == rad.CutoffRemainder.Lost
        assert cutoff.stage == rad.CutoffStage.BeforeCombining
        assert rad.AccumConfig().cutoff.fraction == 0.0

    def test_cutoff_travels_into_accum_config(self):
        config = rad.AccumConfig(
            cutoff=rad.CouplingCutoff(
                fraction=0.005, pair_rule=rad.CutoffPairRule.BothFaces
            )
        )
        assert config.cutoff.fraction == pytest.approx(0.005)
        assert config.cutoff.pair_rule == rad.CutoffPairRule.BothFaces
        config.cutoff = rad.CouplingCutoff(limit=rad.CutoffLimit.AtLeast)
        assert config.cutoff.limit == rad.CutoffLimit.AtLeast

    def test_default_rule_on_four_faces(self):
        matrix = _csr(self._FOUR_FACES)
        cut, summary = rad.cut_couplings(
            matrix, rad.CouplingCutoff(fraction=0.25)
        )
        assert summary.removed == 3
        assert summary.removed_total == 3.5
        # The couplings 0-2, 0-3 and 1-2 go; each face books its loss in its
        # lost column, so every face keeps its total.
        np.testing.assert_array_equal(
            _densify(cut),
            [
                [1.0, 4.0, 0.0, 0.0, 2.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.75],
                [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.5],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
            ],
        )
        # The argument is left as it was.
        np.testing.assert_array_equal(_densify(matrix), self._FOUR_FACES)

    def test_node_matrix_with_a_space_node(self):
        # The same couplings between the nodes 0, 1, 3 and 4, with the space
        # node at row 2: its couplings are kept and take the Space remainder.
        nodes = _csr(
            [
                [1.0, 4.0, 2.0, 1.0, 2.0],
                [0.0, 0.0, 0.0, 0.5, 8.0],
                [0.0, 0.0, 0.0, 0.75, 0.0],
                [0.0, 0.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        cut, summary = rad.cut_couplings(
            nodes,
            rad.CouplingCutoff(
                fraction=0.25, remainder=rad.CutoffRemainder.Space
            ),
            space_node=2,
        )
        assert summary.removed == 3
        np.testing.assert_array_equal(
            _densify(cut),
            [
                [1.0, 4.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0, 8.0],
                [0.0, 0.0, 0.0, 2.25, 2.0],
                [0.0, 0.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )

    def test_what_cannot_be_applied_is_refused(self):
        with pytest.raises(ValueError):
            rad.cut_couplings(
                _csr(self._FOUR_FACES), rad.CouplingCutoff(fraction=1.0)
            )
        with pytest.raises(ValueError):
            rad.cut_couplings(
                _csr([[0.0, 1.0], [1.0, 0.0]]),
                rad.CouplingCutoff(fraction=0.1),
            )
        # The Space remainder of a square matrix needs its space node.
        with pytest.raises(ValueError):
            rad.cut_couplings(
                _csr([[0.0, 1.0], [0.0, 0.0]]),
                rad.CouplingCutoff(
                    fraction=0.1, remainder=rad.CutoffRemainder.Space
                ),
            )


class TestGebhart:
    """CPU diffuse-gray services: no GPU involved, so they run everywhere."""

    # Two infinite parallel gray plates (F12 = F21 = 1, closed enclosure) have
    # the closed-form Gebhart matrix below for equal emissivities. With unit
    # areas the stored G(0,1) = A_0 F_01 is 1.0, in the upper triangle only.
    _UNIT_AREAS = np.array([1.0, 1.0], dtype=np.float64)

    @staticmethod
    def _closed_pair_vf(cols=2):
        dense = np.zeros((2, cols))
        dense[0, 1] = 1.0
        return csr_matrix(dense)

    def test_gebhart_factors_two_plate_closed_form(self):
        eps = 0.5
        b = _densify(
            rad.gebhart_factors(
                self._closed_pair_vf(), np.array([eps, eps]), self._UNIT_AREAS
            )
        )
        # B = (I - F R)^-1 F E with R = 1 - eps: off-diagonal 2/3, diagonal 1/3.
        np.testing.assert_allclose(b, [[1 / 3, 2 / 3], [2 / 3, 1 / 3]])
        # A closed enclosure re-absorbs everything: rows sum to 1.
        np.testing.assert_allclose(b.sum(axis=1), [1.0, 1.0])
        # eps * B12 is the classic script-F = 1/(1/e1 + 1/e2 - 1).
        np.testing.assert_allclose(eps * b[0, 1], 1.0 / (1 / eps + 1 / eps - 1))

    def test_gebhart_factors_recovers_both_directions_from_the_areas(self):
        # Unequal areas: the single stored G(0,1) is A_0 F_01 = A_1 F_10, so
        # F_01 = 1 and F_10 = 0.5 come back from the areas alone.
        areas = np.array([1.0, 2.0], dtype=np.float64)
        dense = np.zeros((2, 2))
        dense[0, 1] = 1.0
        eps = np.array([1.0, 1.0])

        b = _densify(rad.gebhart_factors(csr_matrix(dense), eps, areas))
        # Black surfaces re-emit nothing, so B is F itself.
        np.testing.assert_allclose(b, [[0.0, 1.0], [0.5, 0.0]])

    def test_gebhart_rejects_a_lower_triangle_entry(self):
        # The transpose of a stored coupling is not a second coupling; folding
        # it in would count the pair twice.
        both_triangles = _csr([[0.0, 1.0], [1.0, 0.0]])
        with pytest.raises(ValueError):
            rad.gebhart_factors(
                both_triangles, np.array([0.5, 0.5]), self._UNIT_AREAS
            )

    def test_absorb_diffuse_sources_spreads_by_the_exchange(self):
        # Three faces of areas 1, 2, 0.5 and solar absorptances 0.5, 0.25, 0
        # (A a = 0.5, 0.5, 0); the stored upper triangle gives B_00 = 0.1,
        # B_01 = B_10 = 0.2 and B_11 = 0.04, the rest of each row to space.
        props = np.array(
            [
                [0.9, 0.0, 0.0, 0.5, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.25, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        table = rad.MaterialTable(
            props, np.array([0, 1, 2], dtype=np.int32), np.ones(3, dtype=bool)
        )
        areas = np.array([1.0, 2.0, 0.5])
        dense = np.zeros((3, 3 + rad.num_virtual_columns))
        dense[0, 0], dense[0, 1], dense[1, 1] = 0.05, 0.1, 0.02
        dense[0, 3], dense[1, 3] = 0.35, 0.38
        absorbed = rad.absorb_diffuse_sources(
            csr_matrix(dense), rad.Band.Solar, table, areas, np.array([2.0, 4.0, 0.0])
        )
        np.testing.assert_allclose(absorbed, [1.0, 0.56, 0.0], rtol=1e-12)
        # The face that absorbs nothing cannot send light out.
        with pytest.raises(ValueError):
            rad.absorb_diffuse_sources(
                csr_matrix(dense), rad.Band.Solar, table, areas, np.array([0.0, 0.0, 1.0])
            )

    def test_gebhart_factors_accepts_bucket_carrying_vf(self):
        # A traced VF result carries the virtual columns; the bucket columns
        # never re-emit, so both shapes solve the same system.
        eps = np.array([0.5, 0.5])
        square = _densify(
            rad.gebhart_factors(self._closed_pair_vf(), eps, self._UNIT_AREAS)
        )
        with_buckets = _densify(
            rad.gebhart_factors(
                self._closed_pair_vf(2 + rad.num_virtual_columns),
                eps,
                self._UNIT_AREAS,
            )
        )
        np.testing.assert_allclose(with_buckets, square)

    def test_gebhart_factors_space_policy_renormalizes(self):
        # An open enclosure: each plate sees the other with 0.5 only.
        dense = np.zeros((2, 2))
        dense[0, 1] = 0.5
        vf = csr_matrix(dense)
        eps = np.array([0.5, 0.5])

        as_space = _densify(rad.gebhart_factors(vf, eps, self._UNIT_AREAS, 1.0))
        # policy 1.0 keeps the deficit as a real view to space: rows lose it.
        assert as_space.sum(axis=1)[0] < 1.0
        # policy 0.0 treats the deficit as Monte-Carlo noise and renormalizes,
        # which recovers the closed two-plate answer.
        renormalized = _densify(
            rad.gebhart_factors(vf, eps, self._UNIT_AREAS, 0.0)
        )
        np.testing.assert_allclose(
            renormalized, [[1 / 3, 2 / 3], [2 / 3, 1 / 3]]
        )

    def test_gebhart_node_factors_reciprocity(self):
        eps = 0.5
        node_numbers = np.array([10, 20], dtype=np.int32)
        gr = _densify(
            rad.gebhart_node_factors(
                self._closed_pair_vf(),
                np.array([eps, eps]),
                node_numbers,
                self._UNIT_AREAS,
            )
        )
        # GR(m, n) = sum A_i eps_i B_ij: eps * B with unit areas.
        np.testing.assert_allclose(
            gr, [[eps / 3, 2 * eps / 3], [2 * eps / 3, eps / 3]]
        )
        # Reciprocity: GR is symmetric.
        np.testing.assert_allclose(gr, gr.T)

    def test_gebhart_rejects_bad_emissivity(self):
        with pytest.raises(ValueError):
            rad.gebhart_factors(
                self._closed_pair_vf(), np.array([0.5, 1.5]), self._UNIT_AREAS
            )

    def test_gebhart_rejects_mismatched_sizes(self):
        with pytest.raises(ValueError):
            rad.gebhart_factors(
                self._closed_pair_vf(), np.array([0.5]), self._UNIT_AREAS
            )


def _build_panel_model():
    """A single meshed rectangle with an optical material and node numbers."""
    tmesh = gmm.ThermalMesh()
    tmesh.radiative_active_side = gmm.ActiveSide.BOTH
    tmesh.side1_optical = gmm.OpticalMaterial("white", 0.9, 0.2)
    tmesh.side2_optical = gmm.OpticalMaterial("white", 0.9, 0.2)
    tmesh.node1_start = 100
    tmesh.node1_step = 0
    tmesh.node2_start = 200
    tmesh.node2_step = 0

    rectangle = gmm.Rectangle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    model = gmm.GeometryModel("panel_demo")
    model.add(gmm.GeometryItem("panel", rectangle, tmesh))
    model.create_mesh()
    return model


class TestGmmRadiativeEntryPoints:
    def test_mesh_parts_default_single_remainder(self):
        model = _build_panel_model()
        parts = model.mesh_parts()
        assert len(parts) == 1
        part = parts[0]
        assert isinstance(part.mesh, gmm.TriMeshF)
        assert isinstance(part.kind, rad.PartKind)
        # The remainder part carries the whole (unsplit) mesh.
        assert part.mesh.nt() == model.mesh.nt()

    def test_material_table_shapes(self):
        model = _build_panel_model()
        table = model.material_table()
        nf = model.mesh.nf()
        assert table.num_faces() == nf
        assert np.asarray(table.properties).shape[1] == 6
        assert np.asarray(table.face_material).shape[0] == nf
        assert np.asarray(table.face_active).shape[0] == nf
        # At least one material was assigned (the white paint on both sides).
        assert table.num_materials() >= 1


@pytest.mark.skipif(
    _NO_METAL_RT_DEVICE,
    reason="no ray-tracing-capable Metal GPU (needs Apple9; macOS CI VMs are Apple5)",
)
class TestViewFactorEndToEnd:
    def test_device_available(self):
        # Off macOS a device (hardware or lavapipe) must exist; on macOS this
        # class only runs when an Apple9 GPU is present.
        assert rad.is_available()

    def test_device_and_scene(self):
        info_list = rad.enumerate_devices()
        assert any(d.ray_tracing for d in info_list)

        device = rad.Device.create()
        assert device.info.ray_tracing
        assert device.memory_budget() > 0

        model = _build_panel_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        nf = scene.num_faces()
        assert nf == model.mesh.nf()
        assert np.asarray(scene.face_areas()).shape[0] == nf

        acc = rad.VfAccumulator(scene)
        scene.accumulate_vf(acc, rad.TraceSettings(rays_per_face=1024, seed=0))
        result = acc.result()

        # Columns carry the virtual space/inactive/lost buckets.
        assert result.vf.shape == (nf, nf + rad.num_virtual_columns)
        assert np.asarray(result.row_sums).shape[0] == nf
        # With the buckets included every emitting row closes at exactly 1.
        row_sums = np.asarray(result.row_sums)
        np.testing.assert_allclose(row_sums, np.ones(nf), atol=1e-12)
        assert result.stats.total_rays > 0
        # Nothing asked for the raw both-triangle matrix.
        assert result.full_vf is None

        # An isolated panel sees nothing: all of it goes to the space bucket.
        # The stored value is extensive, so a fully escaping row carries its
        # own area there rather than a view factor of 1.
        areas = np.asarray(scene.face_areas())
        dense = _densify(result.vf)
        np.testing.assert_allclose(
            dense[:, nf + rad.space_column_offset], areas, atol=1e-12
        )
        # Only the upper triangle of the real face columns is stored.
        assert np.count_nonzero(np.tril(dense[:, :nf], k=-1)) == 0

    def test_keep_full_matrix_returns_both_triangles(self):
        device = rad.Device.create()
        model = _build_panel_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        config = rad.AccumConfig(
            triangulation=rad.TriangulationConfig(keep_full_matrix=True)
        )
        acc = rad.VfAccumulator(scene, config)
        scene.accumulate_vf(acc, rad.TraceSettings(rays_per_face=256, seed=0))
        result = acc.result()

        assert result.full_vf is not None
        assert result.full_vf.shape == result.vf.shape

    def test_estimate_memory(self):
        device = rad.Device.create()
        model = _build_panel_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        nf = scene.num_faces()

        estimate = rad.estimate_memory(scene)
        # u64 cells over nf x (nf + virtual columns).
        assert estimate.gpu_bytes_per_tile_row == (nf + rad.num_virtual_columns) * 8
        assert estimate.gpu_bytes_dense == nf * estimate.gpu_bytes_per_tile_row
        assert estimate.host_bytes_block == estimate.gpu_bytes_dense
        assert estimate.gpu_bytes_scene > 0

        tiled = rad.estimate_memory(
            scene,
            rad.AccumConfig(layout=rad.AccumLayout.Tiled, tile_rows=1),
        )
        assert tiled.host_bytes_block == tiled.gpu_bytes_per_tile_row

    def test_update_materials_without_rebuild(self):
        device = rad.Device.create()
        model = _build_panel_model()
        table = model.material_table()
        scene = rad.RadiativeScene(device, model.mesh_parts(), table)

        # Same mapping and activity, different property rows (an EOL swap).
        props = np.asarray(table.properties).copy()
        props[:, 0] = 0.5
        eol = rad.MaterialTable(
            props,
            np.asarray(table.face_material),
            np.asarray(table.face_active),
        )
        scene.update_materials(eol)
        np.testing.assert_allclose(
            np.asarray(scene.materials().properties)[:, 0], 0.5
        )


@pytest.mark.skipif(
    _NO_METAL_RT_DEVICE,
    reason="no ray-tracing-capable Metal GPU (needs Apple9; macOS CI VMs are Apple5)",
)
class TestExchangeEndToEnd:
    def test_isolated_panel_sends_everything_to_space(self):
        device = rad.Device.create()
        model = _build_panel_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        nf = scene.num_faces()
        table = scene.materials()

        acc = rad.ExchangeAccumulator(scene, rad.Band.IR)
        scene.accumulate_exchange(
            acc, rad.TraceSettings(rays_per_face=1024, seed=0)
        )
        result = acc.result()

        assert result.band == rad.Band.IR
        assert result.factors.shape == (nf, nf + rad.num_virtual_columns)
        assert result.full_factors is None
        # The coupling cut-off is off by default.
        assert result.stats.cutoff_removed == 0
        assert result.stats.cutoff_removed_total == 0.0
        # The kernel flushes every ray's balance into a column, so the
        # conservation residue is zero by construction, not within noise.
        assert acc.conservation_error() == 0

        # The two sides of an isolated panel face away from each other and see
        # nothing: all emitted energy escapes. The stored value is extensive,
        # so a fully escaping row carries its emissive area A_i eps_i.
        eps = np.asarray(table.properties)[
            np.asarray(table.face_material), 0
        ]
        emissive_area = np.asarray(scene.face_areas()) * eps
        dense = _densify(result.factors)
        np.testing.assert_allclose(
            dense[:, nf + rad.space_column_offset], emissive_area, atol=1e-9
        )

    def test_reset_clears_the_accumulator(self):
        device = rad.Device.create()
        model = _build_panel_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        acc = rad.ExchangeAccumulator(scene, rad.Band.Solar)
        scene.accumulate_exchange(
            acc, rad.TraceSettings(rays_per_face=256, seed=0)
        )
        assert acc.result().stats.total_rays > 0
        acc.reset()
        assert acc.result().stats.total_rays == 0

    def test_node_accumulator_matches_the_aggregated_faces(self):
        device = rad.Device.create()
        model = _build_facing_panels_model()
        scene = rad.RadiativeScene(
            device, model.mesh_parts(), model.material_table()
        )
        nf = scene.num_faces()
        assert nf == 4
        # Panel A's sides in two nodes, panel B's inner side in a third, its
        # outer side in none.
        node_numbers = np.array([10, 11, 20, -1], dtype=np.int32)
        settings = rad.TraceSettings(rays_per_face=4096, seed=1)

        faces = rad.ExchangeAccumulator(scene, rad.Band.IR)
        scene.accumulate_exchange(faces, settings)
        summed = rad.aggregate_matrix(faces.result().factors, node_numbers)

        nodes = rad.NodeExchangeAccumulator(scene, rad.Band.IR, node_numbers)
        scene.accumulate_exchange(nodes, settings)
        result = nodes.result()

        assert list(result.nodes) == [10, 11, 20]
        assert result.factors.shape == (3, 3 + rad.num_node_virtual_columns)
        couplings = result.factors.toarray()[:, :3]
        expected = _densify(summed.matrix)
        assert expected[0, 2] > 0.0
        np.testing.assert_allclose(couplings, expected, rtol=2e-6, atol=1e-12)
        assert result.intra_node_total == pytest.approx(
            summed.intra_node_total, rel=2e-6, abs=1e-12
        )
        assert result.stats.rays_per_face == 4096


def _build_facing_panels_model():
    """Two unit panels half a unit apart, facing each other."""
    model = gmm.GeometryModel("facing_panels")
    corners = (
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 0.0, 0.5]),
    )
    for name, (p1, p2, p3) in zip(("panel_a", "panel_b"), corners):
        tmesh = gmm.ThermalMesh()
        tmesh.radiative_active_side = gmm.ActiveSide.BOTH
        tmesh.side1_optical = gmm.OpticalMaterial("grey", 0.6, 0.6)
        tmesh.side2_optical = gmm.OpticalMaterial("grey", 0.6, 0.6)
        rectangle = gmm.Rectangle(np.array(p1), np.array(p2), np.array(p3))
        model.add(gmm.GeometryItem(name, rectangle, tmesh))
    model.create_mesh()
    return model


@pytest.mark.skipif(
    _NO_METAL_RT_DEVICE,
    reason="no ray-tracing-capable Metal GPU (needs Apple9; macOS CI VMs are Apple5)",
)
class TestSolarEndToEnd:
    def test_normal_incidence_cosine_law(self):
        device = rad.Device.create()
        model = _build_panel_model()
        table = model.material_table()
        scene = rad.RadiativeScene(device, model.mesh_parts(), table)

        # The panel is the unit square at z = 0 with side 1 (slot 0) facing +z.
        irradiance = 1361.0
        sun = rad.SolarState(np.array([0.0, 0.0, -1.0]), irradiance)
        acc = rad.SolarAccumulator(scene)
        scene.accumulate_solar(
            sun, acc, rad.TraceSettings(rays_per_face=1024, seed=0)
        )
        result = acc.result()

        nf = scene.num_faces()
        direct = np.asarray(result.direct)
        total = np.asarray(result.total)
        assert direct.shape[0] == nf
        assert total.shape[0] == nf

        # Results are WATTS: alpha_solar * S * area * cos(0) on the lit side.
        material_row = int(np.asarray(table.face_material)[0])
        alpha = float(np.asarray(table.properties)[material_row, 3])
        area = float(np.asarray(scene.face_areas())[0])
        expected = alpha * irradiance * area
        assert direct[0] == pytest.approx(expected, rel=1e-3)
        # The back side never sees the sun.
        assert direct[1] == 0.0
        assert total[1] == 0.0


class TestDirectionGrid:
    """The escape tally's grid: pure CPU, tested everywhere."""

    def test_size_and_solid_angle(self):
        assert rad.DirectionGrid.max_resolution == 4096
        grid = rad.DirectionGrid(8)
        assert grid.resolution() == 8
        assert grid.num_bins() == 64
        assert grid.bin_solid_angle() == pytest.approx(4.0 * np.pi / 64.0, rel=1e-15)

    def test_resolution_out_of_range(self):
        with pytest.raises(ValueError):
            rad.DirectionGrid(0)
        with pytest.raises(ValueError):
            rad.DirectionGrid(rad.DirectionGrid.max_resolution + 1)

    def test_square_and_direction_are_inverse(self):
        rng = np.random.default_rng(3)
        for d in rng.normal(size=(200, 3)):
            u, v = np.asarray(rad.DirectionGrid.square(d))
            back = np.asarray(rad.DirectionGrid.direction(u, v))
            np.testing.assert_allclose(back, d / np.linalg.norm(d), atol=1e-10)
        for u, v in rng.uniform(-1.0, 1.0, size=(200, 2)):
            point = rad.DirectionGrid.square(rad.DirectionGrid.direction(u, v))
            np.testing.assert_allclose(np.asarray(point), [u, v], atol=1e-10)

    def test_invalid_points_refused(self):
        with pytest.raises(ValueError):
            rad.DirectionGrid.square(np.zeros(3))
        with pytest.raises(ValueError):
            rad.DirectionGrid.direction(1.5, 0.0)

    def test_bin_of_a_cell_centre(self):
        grid = rad.DirectionGrid(8)
        for b in range(grid.num_bins()):
            centre = np.asarray(grid.center(b))
            assert np.linalg.norm(centre) == pytest.approx(1.0, abs=1e-12)
            assert grid.bin(centre) == b
        with pytest.raises(IndexError):
            grid.center(grid.num_bins())

    def test_cells_nest_two_by_two(self):
        coarse, fine = rad.DirectionGrid(4), rad.DirectionGrid(8)
        rng = np.random.default_rng(5)
        for d in rng.normal(size=(500, 3)):
            row, column = divmod(fine.bin(d), 8)
            assert coarse.bin(d) == (row // 2) * 4 + column // 2

    def test_cells_hold_equal_solid_angles(self):
        # Directions spread uniformly over the sphere fill every cell alike.
        grid = rad.DirectionGrid(4)
        samples = 64_000
        rng = np.random.default_rng(7)
        bins = [grid.bin(d) for d in rng.normal(size=(samples, 3))]
        counts = np.bincount(bins, minlength=grid.num_bins())
        mean = samples / grid.num_bins()
        sigma = np.sqrt(mean * (1.0 - 1.0 / grid.num_bins()))
        assert np.all(np.abs(counts - mean) < 5.0 * sigma)

    def test_escape_tally_config(self):
        assert rad.EscapeTallyConfig().resolution == 0
        config = rad.EscapeTallyConfig(resolution=16)
        assert config.resolution == 16
        config.resolution = 32
        assert config.resolution == 32


# The Metal backend refuses an escape tally; Vulkan traces it.
_TALLY_TRACED = platform.system() != "Darwin"


def _lambert_cell_shares(grid, normal, sub=16, edge=128):
    """The share of a Lambert emitter facing `normal` that leaves through each cell.

    (1 / pi) times the integral of max(0, cos) over the cell, on a uniform
    sub x sub sub-grid of the cell's square (the map has a constant
    Jacobian, so that samples the cell's directions uniformly). Also which
    cells lie wholly behind the emitter: the cosine is linear in the
    direction, so its largest value over a cell that does not hold `normal`
    is on the cell's boundary, sampled at `edge` points per side.
    """
    n = grid.resolution()

    def cosine(u, v):
        return float(np.asarray(rad.DirectionGrid.direction(u, v)) @ normal)

    offsets = (np.arange(sub) + 0.5) / sub
    along = np.linspace(0.0, 1.0, edge + 1)
    shares = np.zeros(grid.num_bins())
    behind = np.zeros(grid.num_bins(), dtype=bool)
    own = grid.bin(normal)
    for b in range(grid.num_bins()):
        row, column = divmod(b, n)
        u0, v0, side = -1.0 + 2.0 * column / n, -1.0 + 2.0 * row / n, 2.0 / n
        inside = [
            max(0.0, cosine(u, v))
            for u in u0 + side * offsets
            for v in v0 + side * offsets
        ]
        shares[b] = grid.bin_solid_angle() * float(np.mean(inside)) / np.pi
        boundary = [
            cosine(u, v)
            for t in along
            for u, v in (
                (u0 + side * t, v0),
                (u0 + side * t, v0 + side),
                (u0, v0 + side * t),
                (u0 + side, v0 + side * t),
            )
        ]
        behind[b] = b != own and max(boundary) < -1e-9
    return shares, behind


def _scene_of(model):
    return rad.RadiativeScene(rad.Device.create(), model.mesh_parts(), model.material_table())


def _build_tilted_panel_model(tilt_deg):
    """A unit panel turned about y by `tilt_deg`: side 1 faces (sin, 0, cos).

    Both sides grey and active, IR emissivity 0.9, solar absorptance 0.2.
    """
    tilt = np.radians(tilt_deg)
    tmesh = gmm.ThermalMesh()
    tmesh.radiative_active_side = gmm.ActiveSide.BOTH
    tmesh.side1_optical = gmm.OpticalMaterial("white", 0.9, 0.2)
    tmesh.side2_optical = gmm.OpticalMaterial("white", 0.9, 0.2)
    rectangle = gmm.Rectangle(
        np.array([0.0, 0.0, 0.0]),
        np.array([np.cos(tilt), 0.0, -np.sin(tilt)]),
        np.array([0.0, 1.0, 0.0]),
    )
    model = gmm.GeometryModel("tilted_panel")
    model.add(gmm.GeometryItem("panel", rectangle, tmesh))
    model.create_mesh()
    return model


@pytest.mark.skipif(
    _NO_METAL_RT_DEVICE,
    reason="no ray-tracing-capable Metal GPU (needs Apple9; macOS CI VMs are Apple5)",
)
@pytest.mark.skipif(not _TALLY_TRACED, reason="the Metal backend does not trace the escape tally yet")
class TestEscapeTallyEndToEnd:
    def test_no_tally_unless_asked(self):
        scene = _scene_of(_build_panel_model())
        acc = rad.ExchangeAccumulator(scene, rad.Band.IR)
        scene.accumulate_exchange(acc, rad.TraceSettings(rays_per_face=256, seed=0))
        assert acc.result().escape is None

    @pytest.mark.parametrize(
        ("band", "tilt_deg"),
        [("IR", 0.0), ("Solar", 40.0)],
    )
    def test_isolated_panel_follows_the_cosine_law(self, band, tilt_deg):
        # A panel turned about y by `tilt_deg`: side 1 faces (sin, 0, cos). A
        # tilted normal tells apart a binning with u and v swapped or an axis
        # mirrored, which a normal along z would not.
        scene = _scene_of(_build_tilted_panel_model(tilt_deg))
        nf = scene.num_faces()
        grid = rad.DirectionGrid(8)
        rays = 1 << 16
        traced_band = getattr(rad.Band, band)
        acc = rad.ExchangeAccumulator(scene, traced_band, escape=rad.EscapeTallyConfig(8))
        scene.accumulate_exchange(acc, rad.TraceSettings(rays_per_face=rays, seed=2))
        result = acc.result()
        assert acc.conservation_error() == 0
        assert result.escape.shape == (nf, grid.num_bins())
        tally = result.escape.toarray()
        space = result.factors.toarray()[:, nf + rad.space_column_offset]
        # A row splits the space column over the cells.
        np.testing.assert_allclose(tally.sum(axis=1), space, rtol=1e-12)

        # The band's absorptance scales the row: IR emissivity, solar absorptance.
        table = scene.materials()
        column = 0 if band == "IR" else 3
        absorptance = np.asarray(table.properties)[np.asarray(table.face_material), column]
        absorbing_area = np.asarray(scene.face_areas()) * absorptance
        tilt = np.radians(tilt_deg)
        side1 = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
        # Face 0 is side 1 of the panel, face 1 side 2.
        for face, normal in ((0, side1), (1, -side1)):
            expected, behind = _lambert_cell_shares(grid, normal)
            share = tally[face] / absorbing_area[face]
            sigma = np.sqrt(expected * (1.0 - expected) / rays)
            assert np.all(np.abs(share - expected) <= 5.0 * sigma + 1e-12)
            # Cells wholly behind the face receive nothing at all (along z, 12
            # of the 64: the cells that touch the equator at a corner do not
            # count as behind it).
            assert np.count_nonzero(behind) >= grid.num_bins() // 8
            assert np.all(share[behind] == 0.0)

    def test_tally_leaves_the_factors_alone_and_layouts_agree(self):
        scene = _scene_of(_build_facing_panels_model())
        nf = scene.num_faces()
        settings = rad.TraceSettings(rays_per_face=4096, seed=1)
        escape = rad.EscapeTallyConfig(16)
        plain = rad.ExchangeAccumulator(scene, rad.Band.IR)
        dense = rad.ExchangeAccumulator(scene, rad.Band.IR, escape=escape)
        tiled = rad.ExchangeAccumulator(
            scene,
            rad.Band.IR,
            rad.AccumConfig(layout=rad.AccumLayout.Tiled, tile_rows=1),
            escape,
        )
        for acc in (plain, dense, tiled):
            scene.accumulate_exchange(acc, settings)
        without, with_dense, with_tiled = plain.result(), dense.result(), tiled.result()
        np.testing.assert_array_equal(without.factors.toarray(), with_dense.factors.toarray())
        np.testing.assert_array_equal(with_dense.escape.toarray(), with_tiled.escape.toarray())
        assert dense.conservation_error() == 0
        assert tiled.conservation_error() == 0
        # The inner sides (faces 0 and 2) see each other: part of their rows
        # stays in the scene. The outer sides (1 and 3) see nothing.
        tally = with_dense.escape.toarray()
        space = with_dense.factors.toarray()[:, nf + rad.space_column_offset]
        np.testing.assert_allclose(tally.sum(axis=1), space, rtol=1e-12, atol=1e-15)
        table = scene.materials()
        eps = np.asarray(table.properties)[np.asarray(table.face_material), 0]
        emissive_area = np.asarray(scene.face_areas()) * eps
        assert np.all(tally.sum(axis=1)[[0, 2]] < 0.9 * emissive_area[[0, 2]])
        np.testing.assert_allclose(tally.sum(axis=1)[[1, 3]], emissive_area[[1, 3]], rtol=1e-9)

        dense.reset()
        cleared = dense.result()
        assert cleared.escape is not None
        assert cleared.escape.nnz == 0

    def test_node_rows_sum_the_face_rows(self):
        scene = _scene_of(_build_facing_panels_model())
        node_numbers = np.array([10, 11, 20, -1], dtype=np.int32)
        settings = rad.TraceSettings(rays_per_face=4096, seed=1)
        escape = rad.EscapeTallyConfig(8)
        faces = rad.ExchangeAccumulator(scene, rad.Band.IR, escape=escape)
        nodes = rad.NodeExchangeAccumulator(scene, rad.Band.IR, node_numbers, escape=escape)
        scene.accumulate_exchange(faces, settings)
        scene.accumulate_exchange(nodes, settings)
        face_tally = faces.result().escape.toarray()
        result = nodes.result()
        assert nodes.escape_balance_error() == 0

        assert list(result.nodes) == [10, 11, 20]
        tally = result.escape.toarray()
        assert tally.shape == (3, 64)
        summed = np.stack([face_tally[node_numbers == n].sum(axis=0) for n in (10, 11, 20)])
        assert summed.min() >= 0.0
        assert summed.sum() > 0.0
        np.testing.assert_allclose(tally, summed, rtol=2e-6, atol=1e-12)
        space = result.factors.toarray()[:, 3 + rad.space_column_offset]
        np.testing.assert_allclose(tally.sum(axis=1), space, rtol=1e-12, atol=1e-15)
        plain = rad.NodeExchangeAccumulator(scene, rad.Band.IR, node_numbers)
        scene.accumulate_exchange(plain, settings)
        assert plain.result().escape is None

    def test_resolution_above_the_grid_refused(self):
        scene = _scene_of(_build_facing_panels_model())
        too_fine = rad.EscapeTallyConfig(rad.DirectionGrid.max_resolution + 1)
        with pytest.raises(ValueError):
            rad.ExchangeAccumulator(scene, rad.Band.IR, escape=too_fine)
        with pytest.raises(ValueError):
            rad.NodeExchangeAccumulator(
                scene, rad.Band.IR, np.array([10, 11, 20, -1], dtype=np.int32), escape=too_fine
            )

    def test_planet_part_and_normal_emission_refused(self):
        # A planet part would absorb the escapes toward it: no tally there.
        model = _build_facing_panels_model()
        parts = model.mesh_parts(["panel_b"])
        for part in parts:
            if part.kind == rad.PartKind.Articulated:
                part.kind = rad.PartKind.CelestialBody
        with_planet = rad.RadiativeScene(rad.Device.create(), parts, model.material_table())
        rad.ExchangeAccumulator(with_planet, rad.Band.IR)
        with pytest.raises(ValueError):
            rad.ExchangeAccumulator(with_planet, rad.Band.IR, escape=rad.EscapeTallyConfig(8))
        # The reciprocity of the tally needs diffuse emission.
        scene = _scene_of(_build_facing_panels_model())
        acc = rad.ExchangeAccumulator(scene, rad.Band.IR, escape=rad.EscapeTallyConfig(8))
        with pytest.raises(ValueError):
            scene.accumulate_exchange(
                acc, rad.TraceSettings(rays_per_face=64, normal_emission=True)
            )

    def test_memory_estimate_counts_the_tally(self):
        scene = _scene_of(_build_facing_panels_model())
        nf = scene.num_faces()
        row = 16 * 16 * 8
        assert rad.estimate_memory(scene).gpu_bytes_escape == 0
        dense = rad.estimate_memory(scene, rad.AccumConfig(), rad.EscapeTallyConfig(16))
        assert dense.gpu_bytes_escape == nf * row
        assert dense.host_bytes_escape_readback == nf * row
        assert dense.host_bytes_escape_rows == 0
        tiled = rad.estimate_memory(
            scene,
            rad.AccumConfig(layout=rad.AccumLayout.Tiled, tile_rows=1),
            rad.EscapeTallyConfig(16),
        )
        assert tiled.gpu_bytes_escape == row
        assert tiled.host_bytes_escape_rows == nf * row
        nodes = rad.estimate_node_memory(scene, 3, escape=rad.EscapeTallyConfig(16))
        assert nodes.gpu_bytes_escape == 3 * row


@pytest.mark.skipif(
    _TALLY_TRACED or not rad.is_available(),
    reason="the refusal is the Metal backend's, on a ray-tracing GPU",
)
def test_metal_refuses_the_escape_tally():
    scene = _scene_of(_build_panel_model())
    with pytest.raises(ValueError):
        rad.ExchangeAccumulator(scene, rad.Band.IR, escape=rad.EscapeTallyConfig(8))
