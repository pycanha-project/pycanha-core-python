#pragma once
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "bindings/utils/logger.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/radiative/optical_tables.hpp"
#include "pycanha-core/radiative/radiative.hpp"
#include "pycanha-core/radiative/retracer.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace pycanha::bindings::radiative {

namespace nb = nanobind;
using namespace nanobind::literals;  // NOLINT(build/namespaces)

namespace rad = pycanha::radiative;
namespace gmm = pycanha::gmm;

// 1:1 nanobind exposure of pycanha::radiative. Zero policy: orbits, environments
// and the apply_to machinery live in the pure-Python pycanha.radiative layer.
// The whole public C++ surface is exposed here: the geometric view-factor,
// multi-bounce exchange and solar paths, the CPU Gebhart and face->node
// aggregation services, and the memory-sizing mechanism the Python layer's
// accumulator policy is built on.
//
// Every sparse result crosses as a scipy.sparse.csr_matrix: the core stores
// them as row-major Eigen sparse matrices, which nanobind converts directly, so
// there is no pycanha-specific CSR type to unpack on the Python side.

// The model as a retracer keeps it. A model that belongs to a ThermalModel is
// shared with its solver registry: the retracer keeps that pointer, not one
// that holds the Python object it was given (ThermalModel.tmm, which keeps the
// ThermalModel alive). Attached to a solver of the same ThermalModel, the
// retracer then makes no cycle the garbage collector cannot see.
inline std::shared_ptr<pycanha::ThermalMathematicalModel> shared_model(
    std::shared_ptr<pycanha::ThermalMathematicalModel> model) {
  try {
    if (auto registered = model->solvers().tmm_ptr(); registered.get() == model.get()) {
      return registered;
    }
  } catch (const std::exception&) {
    // A model outside a ThermalModel has no solver registry.
  }
  return model;
}

// The fold of direction maps with a distant sphere (a CPU service).
inline void register_sphere_fold(nb::module_& m) {
  using Points = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
  nb::class_<rad::DirectionSamples>(
      m, "DirectionSamples",
      "Directions that sample the cells of a direction grid: the samples of a "
      "cell are consecutive and cells come in ascending order.")
      .def(
          "__init__",
          [](rad::DirectionSamples* self, Points directions,
             Eigen::VectorXd share, Eigen::VectorXd radius,
             Eigen::VectorXi cell) {
            new (self) rad::DirectionSamples{std::move(directions),
                                             std::move(share),
                                             std::move(radius), std::move(cell)};
          },
          "directions"_a, "share"_a, "radius"_a, "cell"_a,
          "Build from the (S, 3) unit directions, each sample's share of its "
          "cell's solid angle (a cell's shares add up to 1), the angular "
          "radius [rad] of a cap of each sample's solid angle and each "
          "sample's cell (a column of the maps, non-decreasing).")
      .def_rw("directions", &rad::DirectionSamples::directions,
              "(S, 3) unit directions, scene frame.")
      .def_rw("share", &rad::DirectionSamples::share,
              "(S,) each sample's share of its cell's solid angle.")
      .def_rw("radius", &rad::DirectionSamples::radius,
              "(S,) angular radius [rad] of a cap of the sample's solid "
              "angle.")
      .def_rw("cell", &rad::DirectionSamples::cell,
              "(S,) the cell of each sample, non-decreasing.");

  nb::class_<rad::SphereFold>(
      m, "SphereFold",
      "Loads of a distant sphere per position (rows) and row of the band's "
      "map (columns); empty for a map that was not given. The arrays are "
      "views of the result's own memory, writable, so that they can be "
      "scaled in place.")
      .def_prop_ro(
          "emitted",
          [](rad::SphereFold& r) -> Eigen::Ref<rad::SphereFold::Matrix> {
            return r.emitted;
          },
          nb::rv_policy::reference_internal,
          "map times each cell's covered share: the load of a uniform "
          "diffuse emitter of unit radiosity.")
      .def_prop_ro(
          "reflected",
          [](rad::SphereFold& r) -> Eigen::Ref<rad::SphereFold::Matrix> {
            return r.reflected;
          },
          nb::rv_policy::reference_internal,
          "The same with each sample weighted by max(0, n . sun), n the "
          "sphere's outward normal at the point seen: the load of a diffuse "
          "reflector of unit albedo under unit irradiance.");

  // The maps are read in place (a map of the scipy arrays, no copy): a large
  // map costs no more memory than the column-major copy the fold holds.
  using MapArrays = std::optional<Eigen::Map<rad::SparseMatrix>>;
  m.def(
      "fold_distant_sphere",
      [](const rad::DirectionSamples& samples, const Points& centres,
         const Points& sun, double radius, const MapArrays& emitted_map,
         const MapArrays& reflected_map) {
        std::optional<rad::SparseMatrixRef> emitted;
        std::optional<rad::SparseMatrixRef> reflected;
        if (emitted_map.has_value()) {
          emitted.emplace(*emitted_map);
        }
        if (reflected_map.has_value()) {
          reflected.emplace(*reflected_map);
        }
        return rad::fold_distant_sphere(samples, centres, sun, radius,
                                        emitted, reflected);
      },
      "samples"_a, "centres"_a, "sun"_a, "radius"_a,
      "emitted_map"_a = nb::none(), "reflected_map"_a = nb::none(),
      nb::call_guard<nb::gil_scoped_release>(),
      "Fold direction maps (one column per cell; each band's result has the "
      "rows of its own map) with a sphere of `radius` [m] whose centre, seen "
      "from the spacecraft, is centres[p] (P, 3) and which is lit from the "
      "unit direction sun[p]. Each sample stands for a cap of its solid "
      "angle; the share of it the sphere's disc covers is exact, and the "
      "point seen is where the sample meets the sphere (or the limb point "
      "nearest to a sample that passes by). Positions with the same centre "
      "share the geometry; positions are folded in parallel and the result "
      "does not depend on the threads. The maps are scipy.sparse.csr_matrix "
      "of float64 values and int32 indices (TypeError otherwise), read in "
      "place; they must not change during the call. ValueError for "
      "inconsistent sizes, cells out of order or beyond the maps' columns, a "
      "negative share or radius, a value that is not finite, a direction "
      "that is not a unit vector, a radius not positive or a centre not "
      "outside the sphere. Releases the GIL.");
}

// The radiative couplings that follow temperature-dependent IR emissivities
// during a solve (Solver.set_retracer). Registered after the settings types
// its constructor takes.
inline void register_retracer(nb::module_& m) {
  nb::enum_<rad::PatternState>(
      m, "PatternState",
      "Optical states RadiativeRetracer.initialize() traces to find which node "
      "pairs need a radiative coupling. Each material whose IR emissivity is a "
      "table takes, in every face:")
      .value("LOW", rad::PatternState::LOW,
             "its lowest emissivity (the smallest value of the table),")
      .value("MID", rad::PatternState::MID,
             "the mean of its lowest and highest emissivity,")
      .value("HIGH", rad::PatternState::HIGH, "its highest emissivity.");

  nb::class_<rad::RetracerStatistics>(
      m, "RetracerStatistics", "What a RadiativeRetracer has done since its last initialize().")
      .def_ro("initialize_traces", &rad::RetracerStatistics::initialize_traces,
              "Traces made by initialize(): one per pattern state, plus the one at "
              "the current temperatures.")
      .def_ro("traces", &rad::RetracerStatistics::traces,
              "Every trace since initialize(), those of initialize() included.")
      .def_ro("pattern_couplings", &rad::RetracerStatistics::pattern_couplings,
              "Radiative couplings in the model after initialize().")
      .def_ro("checked_nodes", &rad::RetracerStatistics::checked_nodes,
              "Nodes whose temperature can trigger a retrace: those owning an "
              "active face whose IR emissivity is a table, or every node owning "
              "an active face when retrace_d_emissivity is None (of the listed "
              "nodes, with a threshold per node).")
      .def_ro("faces_without_node", &rad::RetracerStatistics::faces_without_node,
              "Active faces without a node: their properties are taken at 273.15 K "
              "and their couplings dropped.")
      .def_ro("overflow_couplings", &rad::RetracerStatistics::overflow_couplings,
              "Of the last trace: couplings with no slot in the model's radiative "
              "matrices, carried as an internal load.")
      .def_ro("overflow_share", &rad::RetracerStatistics::overflow_share,
              "Their sum over the sum of every coupling of the last trace.")
      .def_ro("space_total", &rad::RetracerStatistics::space_total,
              "Of the last trace, over the faces with a node: the couplings to "
              "space [m^2].")
      .def_ro("inactive_total", &rad::RetracerStatistics::inactive_total,
              "The part absorbed by inactive faces, dropped from the couplings "
              "[m^2].")
      .def_ro("lost_total", &rad::RetracerStatistics::lost_total,
              "The Monte-Carlo residue, dropped from the couplings [m^2].")
      .def_ro("intra_node_total", &rad::RetracerStatistics::intra_node_total,
              "The couplings between two faces of the same node [m^2].")
      .def_ro("last_trace_time", &rad::RetracerStatistics::last_trace_time,
              "Wall time of the last retrace [s].")
      .def_ro("trace_time", &rad::RetracerStatistics::trace_time,
              "Wall time of every retrace since initialize(), those of "
              "initialize() not included [s].")
      .def_ro("last_trace", &rad::RetracerStatistics::last_trace,
              "The ray statistics of the last trace (TraceStats).");

  nb::class_<rad::RadiativeRetracer, pycanha::solvers::Retracer>(
      m, "RadiativeRetracer",
      "IR radiative couplings that follow temperature-dependent emissivities.\n\n"
      "A face takes the optical properties of its material, with the IR "
      "emissivity read from the material's table (OpticalMaterial."
      "emissivity_ir_table) at the temperature of the face's node. "
      "initialize() traces at the pattern states and at the current "
      "temperatures, inserts the node pairs of those traces into the thermal "
      "model and writes every radiative coupling of the model (0 where the "
      "trace has none): a radiative coupling needed besides the traced ones "
      "must be a formula or a callback, which run after the retracer. Attached "
      "to a solver (Solver.set_retracer), it traces again before a callback "
      "when a checked node moved more than its threshold since the last trace, "
      "and accepts convergence only near the temperatures of the trace the "
      "last linear solve used. Only the IR band is traced; solar loads and "
      "solar properties are not touched.")
      .def(
          "__init__",
          [](rad::RadiativeRetracer* self, rad::Device& device,
             const gmm::GeometryModel& geometry,
             std::shared_ptr<pycanha::ThermalMathematicalModel> tmm, NodeNum space_node,
             const rad::TraceSettings& trace, const rad::AccumConfig& accum,
             std::set<rad::PatternState> pattern_states,
             rad::RadiativeRetracer::RetraceThreshold retrace_dT, bool write_back,
             std::optional<double> retrace_d_emissivity) {
            new (self) rad::RadiativeRetracer(device, geometry, shared_model(std::move(tmm)),
                                              space_node, trace, accum,
                                              std::move(pattern_states),
                                              std::move(retrace_dT), write_back,
                                              retrace_d_emissivity);
          },
          "device"_a, "gmm"_a, "tmm"_a, "space_node"_a,
          "trace"_a = rad::TraceSettings{}, "accum"_a = rad::AccumConfig{},
          "pattern_states"_a =
              std::set<rad::PatternState>{rad::PatternState::LOW, rad::PatternState::MID,
                                          rad::PatternState::HIGH},
          "retrace_dT"_a = 0.0, "write_back"_a = true,
          "retrace_d_emissivity"_a.none() = 0.0, nb::keep_alive<1, 2>(),
          "Build the retracer's scene from the geometry model gmm (read here "
          "only: later changes are not seen) for the thermal model tmm, with "
          "space_node as the space node. device must outlive the retracer. "
          "The couplings follow the temperatures only through the tabled "
          "emissivities, so the checked nodes are those owning an active face "
          "whose emissivity is a table. retrace_dT is one threshold [K] for "
          "every checked node, or a dict {node: threshold} checked on the "
          "listed nodes only (a listed node without a tabled face is dropped "
          "with a warning). A checked node traces again when it moved more "
          "than its threshold since the last trace and the emissivity of one "
          "of its tabled faces changed, relative to its value then, by more "
          "than retrace_d_emissivity; with both at 0 (the default) that is any "
          "change of an emissivity. retrace_d_emissivity=None checks every node "
          "owning an active face on its temperature alone. With write_back, "
          "the end of a solve inserts the couplings of the last trace that had "
          "no slot into the model, which then needs initialize() again. Raises "
          "ValueError for a negative threshold, an empty geometry or one the "
          "scene refuses.")
      .def("initialize", &rad::RadiativeRetracer::initialize,
           nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Check the model and the tables, trace at the pattern states and at "
           "the current temperatures, insert the pattern of node pairs and write "
           "every radiative coupling. Call it before the solver's initialize(), "
           "and again after a solve that wrote couplings back. Raises ValueError "
           "when the space node or a node of the geometry is not in the model, a "
           "table is missing or extrapolates linearly, an emissivity leaves "
           "[0, 1], the IR properties of a material add up to more than 1 at a "
           "breakpoint of its table, or a threshold names an unknown node.")
      .def_prop_ro("initialized", &rad::RadiativeRetracer::initialized,
                   "Whether initialize() has run.")
      .def_prop_ro("space_node", &rad::RadiativeRetracer::space_node, "The space node.")
      .def_prop_ro(
          "trace_settings",
          [](const rad::RadiativeRetracer& self) { return self.trace_settings(); },
          "A copy of the trace settings, fixed at construction.")
      .def_prop_ro(
          "accum_config",
          [](const rad::RadiativeRetracer& self) { return self.accum_config(); },
          "A copy of the accumulator configuration, fixed at construction.")
      .def_prop_ro(
          "pattern_states",
          [](const rad::RadiativeRetracer& self) { return self.pattern_states(); },
          "The pattern states initialize() traces.")
      .def_prop_ro(
          "retrace_dT",
          [](const rad::RadiativeRetracer& self) { return self.retrace_dT(); },
          "The retrace threshold: one value [K], or {node: threshold}.")
      .def_prop_ro(
          "retrace_d_emissivity",
          [](const rad::RadiativeRetracer& self) { return self.retrace_d_emissivity(); },
          "The emissivity threshold, relative to the emissivity at the last "
          "trace, or None when the nodes are checked on their temperature "
          "alone.")
      .def_prop_ro("write_back", &rad::RadiativeRetracer::write_back,
                   "Whether the end of a solve writes the overflow couplings "
                   "into the model.")
      .def(
          "statistics",
          [](const rad::RadiativeRetracer& self) { return self.statistics(); },
          "A copy of what the retracer has done since initialize().");
}

// Temperature-dependent absorptances: the checks of the tables a material
// table names, the properties of every face at its temperature, and absorbed
// loads carried from a trace to other absorptances with their error bound.
inline void register_optical_tables(nb::module_& m) {
  m.def("check_optical_tables", &rad::check_optical_tables, "materials"_a,
        "parameters"_a,
        "Check every IR emissivity and solar absorptivity table `materials` "
        "names against `parameters`: present, Constant or Throw "
        "extrapolation, every breakpoint in [0, 1] and, with the band's "
        "specular reflectance and transmissivity of the row, at most 1. "
        "Raises ValueError naming the table and the row.");

  m.def(
      "materials_at_temperatures",
      [](const rad::MaterialTable& materials,
         const Eigen::VectorXd& face_temperatures,
         const pycanha::Parameters& parameters) {
        return rad::materials_at_temperatures(
            materials,
            std::span<const double>(
                face_temperatures.data(),
                static_cast<std::size_t>(face_temperatures.size())),
            parameters);
      },
      "materials"_a, "face_temperatures"_a, "parameters"_a,
      "A material table with one row per face (face f uses row f; -1 kept), "
      "each face's tabled IR emissivity and solar absorptivity at "
      "face_temperatures[f] [K]; NaN keeps the material's numbers. Every "
      "result for the same `materials` has the same face mapping, so a scene "
      "built from one takes any other through update_materials. The tables "
      "are checked first (check_optical_tables).");

  nb::class_<rad::RescaledAbsorption>(
      m, "RescaledAbsorption",
      "Absorbed power per face carried from the absorptances of a trace to "
      "others, with the bound of what that misses.")
      .def_prop_ro(
          "absorbed",
          [](const rad::RescaledAbsorption& r)
              -> Eigen::Ref<const Eigen::VectorXd> { return r.absorbed; },
          nb::rv_policy::reference_internal,
          "(Nf,) W: the traced power times each face's absorptance ratio.")
      .def_ro("bound", &rad::RescaledAbsorption::bound,
              "Upper bound of the sum over faces of |exact - absorbed| [W]; "
              "inf when a face that absorbed nothing now absorbs.");

  m.def(
      "rescale_absorption",
      [](const Eigen::VectorXd& absorbed, const rad::MaterialTable& traced,
         const rad::MaterialTable& current, rad::Band band) {
        return rad::rescale_absorption(
            std::span<const double>(absorbed.data(),
                                    static_cast<std::size_t>(absorbed.size())),
            traced, current, band);
      },
      "absorbed"_a, "traced"_a, "current"_a, "band"_a,
      "Carry the power per face of a trace made with `traced` (a "
      "SolarResult's total, or what faces absorb from any source in that "
      "band) to the absorptances of `current`: each face times current / "
      "traced absorptance (solar absorptivity for Band.Solar, IR emissivity "
      "for Band.IR). Exact for light that arrives straight or through "
      "specular and transmitted paths; the light other faces now reflect "
      "diffusely more or less is at most `bound` in total. The specular "
      "reflectance and transmissivity of the band must not change.");
}

inline void register_radiative(nb::module_& m) {
  // ---- virtual bucket columns ---------------------------------------------
  // Every matrix result appends these columns after the num_faces real
  // ones, so each parcel of emitted energy has an explicit destination and full
  // rows close exactly (a vf row sums to 1; an exchange row conserves energy).
  m.attr("num_virtual_columns") = rad::num_virtual_columns;
  m.attr("space_column_offset") = rad::space_column_offset;
  m.attr("inactive_column_offset") = rad::inactive_column_offset;
  m.attr("lost_column_offset") = rad::lost_column_offset;
  // NodeExchangeResult: the three above at the same offsets after the node
  // columns, then the energy that landed on faces in no node.
  m.attr("num_node_virtual_columns") = rad::num_node_virtual_columns;
  m.attr("unassigned_column_offset") = rad::unassigned_column_offset;

  // ---- enums --------------------------------------------------------------
  nb::enum_<rad::PartKind>(m, "PartKind",
                           "Role of a part inside the raytraced scene.")
      .value("Spacecraft", rad::PartKind::Spacecraft)
      .value("Articulated", rad::PartKind::Articulated)
      .value("CelestialBody", rad::PartKind::CelestialBody);

  nb::enum_<rad::Band>(m, "Band", "Named radiation band (data-model dimension).")
      .value("IR", rad::Band::IR)
      .value("Solar", rad::Band::Solar);

  nb::enum_<rad::Sampler>(
      m, "Sampler",
      "How each ray's emission point and direction are drawn.")
      .value("Random", rad::Sampler::Random,
             "Pseudo-random (PCG), the default.")
      .value("Sobol", rad::Sampler::Sobol,
             "Randomised quasi-Monte Carlo: a 4-D Owen-scrambled Sobol' "
             "sequence per face; unbiased, faster convergence.");

  nb::enum_<rad::SolarSource>(
      m, "SolarSource", "Where the solar kernel's rays start.")
      .value("FaceSamples", rad::SolarSource::FaceSamples,
             "rays_per_face sample points on every emitting face, each with "
             "a shadow ray toward the sun (the default).")
      .value("SunPlane", rad::SolarSource::SunPlane,
             "rays_per_face rays in total from a plane square to the sun "
             "covering the parts: rays go only where the sun reaches.")
      .value("SunGrid", rad::SolarSource::SunGrid,
             "The same plane cut into at least rays_per_face square cells, "
             "one ray per cell at a point drawn for that cell (stratified; "
             "the same rays for the same seed). The sampler does not "
             "apply.");

  nb::enum_<rad::SolarDiffuse>(
      m, "SolarDiffuse",
      "What the solar kernel does with the light a surface reflects "
      "diffusely.")
      .value("Trace", rad::SolarDiffuse::Trace,
             "Follow it ray by ray through every later reflection (the "
             "default).")
      .value("Tally", rad::SolarDiffuse::Tally,
             "Do not follow it: SolarResult.diffuse holds the watts each face "
             "reflects diffusely, and total the direct light plus what "
             "arrives through specular reflections and transmissions; spread "
             "the diffuse light with absorb_diffuse_sources and a solar-band "
             "exchange result of the scene. Vulkan only.");

  nb::enum_<rad::AccumLayout>(
      m, "AccumLayout",
      "Accumulator buffer layout. Both layouts yield bit-identical results for "
      "the same seed (cells accumulate as integers).")
      .value("Dense", rad::AccumLayout::Dense)
      .value("Tiled", rad::AccumLayout::Tiled);

  // Spelled NONE because `None` is a Python keyword; the other two keep their
  // C++ spelling.
  nb::enum_<rad::TriangulationMode>(
      m, "TriangulationMode",
      "How the two independent Monte-Carlo estimates of a face pair are "
      "combined into the single reciprocity-consistent value that is stored.")
      .value("NONE", rad::TriangulationMode::None,
             "Keep the forward estimate as traced. Nothing is combined, so the "
             "stored triangle is still two independent noisy numbers per pair "
             "— the mode to reach for when bisecting an assembly bug.")
      .value("RayDensity", rad::TriangulationMode::RayDensity,
             "Weight each direction by how densely it was sampled. exponent=1 "
             "is exactly inverse-variance weighting; the 0.4 default is the "
             "more aggressive empirical rule the reference implementation "
             "uses.")
      .value("ConstrainedLeastSquares",
             rad::TriangulationMode::ConstrainedLeastSquares,
             "Impose reciprocity AND row closure together, instead of blending "
             "each pair and renormalizing afterwards (which partly undoes the "
             "reciprocity just imposed). Ignores `exponent`.");

  nb::enum_<rad::CutoffStage>(
      m, "CutoffStage",
      "Where the coupling cut-off ranks the couplings of a face.")
      .value("BeforeCombining", rad::CutoffStage::BeforeCombining,
             "Each face ranks its own estimates (itself included) before the "
             "two estimates of a pair are combined; a pair one face gave up is "
             "lowered, a pair both gave up is removed, nothing is booked. "
             "Measured against ESATAN-TMS's ray total cut-off on a closed and "
             "an open enclosure: space is left out of the budget, a self "
             "estimate counts and can be given up, faces are ranked one by "
             "one whatever their node, and the combination weighs by ray "
             "density. Details in the core's settings.hpp.")
      .value("AfterCombining", rad::CutoffStage::AfterCombining,
             "Each face ranks the combined couplings to other faces; "
             "pair_rule and remainder apply.");

  nb::enum_<rad::CutoffLimit>(
      m, "CutoffLimit",
      "Where a face of the coupling cut-off stops marking couplings.")
      .value("AtMost", rad::CutoffLimit::AtMost,
             "Mark while the running total of marked magnitudes stays within "
             "the budget; the coupling that would cross it is kept.")
      .value("AtLeast", rad::CutoffLimit::AtLeast,
             "Mark until the running total reaches the budget, the coupling "
             "that crosses it included.");

  nb::enum_<rad::CutoffPairRule>(
      m, "CutoffPairRule",
      "Which of the two faces of a coupling decides that it is removed.")
      .value("EitherFace", rad::CutoffPairRule::EitherFace,
             "A coupling goes when either face marked it.")
      .value("BothFaces", rad::CutoffPairRule::BothFaces,
             "A coupling goes only when both faces marked it.");

  nb::enum_<rad::CutoffRemainder>(
      m, "CutoffRemainder",
      "Where the coupling cut-off books what it removes.")
      .value("Lost", rad::CutoffRemainder::Lost,
             "In the lost column of both faces: the network no longer carries "
             "it.")
      .value("Space", rad::CutoffRemainder::Space,
             "In the space column of both faces (the space node's couplings in "
             "a square node matrix).");

  // ---- device -------------------------------------------------------------
  nb::class_<rad::DeviceInfo>(m, "DeviceInfo",
                              "One physical Vulkan device as seen by the "
                              "radiative engine.")
      .def_ro("name", &rad::DeviceInfo::name, "Device name reported by the driver.")
      .def_ro("ray_tracing", &rad::DeviceInfo::ray_tracing,
              "True when the device meets the full ray-tracing requirement set.")
      .def_ro("software", &rad::DeviceInfo::software,
              "True for a software implementation (e.g. lavapipe).")
      .def_ro("max_dispatch_rays", &rad::DeviceInfo::max_dispatch_rays,
              "Device-limit upper bound of rays per emitter in one dispatch.")
      .def_ro("index", &rad::DeviceInfo::index,
              "Position in enumerate_devices(); the argument for Device.create().")
      .def("__repr__", [](const rad::DeviceInfo& d) {
        return "<DeviceInfo index=" + std::to_string(d.index) + " name='" +
               d.name + "' ray_tracing=" + (d.ray_tracing ? "True" : "False") +
               " software=" + (d.software ? "True" : "False") + ">";
      });

  m.def("is_available", &rad::is_available,
        "Whether a ray-tracing-capable Vulkan device is present. Cheap and "
        "safe on machines with no Vulkan driver (returns False, never raises).");
  m.def("enumerate_devices", &rad::enumerate_devices,
        "List every Vulkan device visible to the engine (empty when none).");

  nb::class_<rad::Device>(
      m, "Device",
      "Owns the Vulkan instance/device/queues/allocator; one Device can serve "
      "many scenes.")
      .def_static("create", &rad::Device::create, "index"_a = -1,
                  "Create the device at `index` (from enumerate_devices()), or "
                  "the best ray-tracing-capable device when index < 0. Raises "
                  "RuntimeError when no capable device exists.")
      .def_prop_ro("info", &rad::Device::info,
                   nb::rv_policy::reference_internal,
                   "DeviceInfo for the selected device.")
      .def("memory_budget", &rad::Device::memory_budget,
           "DEVICE_LOCAL bytes currently available for new allocations on the "
           "largest heap.");

  // ---- scene inputs -------------------------------------------------------
  nb::class_<rad::ScenePart>(
      m, "ScenePart",
      "A rigid piece of the scene: one BLAS / one TLAS instance. Face ids stay "
      "global across parts.")
      .def(nb::init<>(), "Create a default (empty) scene part.")
      .def(
          "__init__",
          [](rad::ScenePart* self, gmm::TriMeshF mesh,
             gmm::CoordinateTransformation transform, rad::PartKind kind,
             std::uint32_t part_id) {
            new (self) rad::ScenePart{std::move(mesh), std::move(transform), kind,
                                      part_id};
          },
          "mesh"_a, "transform"_a, "kind"_a = rad::PartKind::Spacecraft,
          "part_id"_a = 0,
          "Build a part from its local-frame mesh, part->world transform, kind "
          "and caller-chosen part id.")
      .def_rw("mesh", &rad::ScenePart::mesh, "Part geometry (float32 TriMeshF).")
      .def_rw("transform", &rad::ScenePart::transform,
              "Part->world placement (CoordinateTransformation).")
      .def_rw("kind", &rad::ScenePart::kind, "Part role (PartKind).")
      .def_rw("part_id", &rad::ScenePart::part_id,
              "Caller-chosen identifier echoed in results/instancing.");

  nb::class_<rad::MaterialTable>(
      m, "MaterialTable",
      "Per-face optical material / activity tables consumed by the raytracer.")
      .def(nb::init<>(), "Create an empty material table.")
      .def(
          "__init__",
          [](rad::MaterialTable* self,
             Eigen::Matrix<float, Eigen::Dynamic, 6> properties,
             Eigen::VectorXi face_material,
             Eigen::Matrix<bool, Eigen::Dynamic, 1> face_active) {
            new (self) rad::MaterialTable{.properties = std::move(properties),
                                          .face_material = std::move(face_material),
                                          .face_active = std::move(face_active)};
          },
          "properties"_a, "face_material"_a, "face_active"_a,
          "Build from the (M, 6) material properties, the (Nf,) per-face "
          "material index (-1 = none) and the (Nf,) per-face activity mask.")
      .def_rw("properties", &rad::MaterialTable::properties,
              "(M, 6) rows [eps_ir, spec_ir, tau_ir, alpha_sol, spec_sol, "
              "tau_sol].")
      .def_rw("emissivity_ir_tables", &rad::MaterialTable::emissivity_ir_tables,
              "Per row of `properties`: the table of the model's Parameters "
              "that gives the IR emissivity against temperature, or \"\"; "
              "empty, or one entry per row. A trace reads the numbers; "
              "RadiativeRetracer and materials_at_temperatures read the "
              "tables.")
      .def_rw("absorptivity_solar_tables",
              &rad::MaterialTable::absorptivity_solar_tables,
              "Per row of `properties`: the table of the model's Parameters "
              "that gives the solar absorptivity against temperature, or "
              "\"\"; empty, or one entry per row. A trace reads the numbers; "
              "see materials_at_temperatures and rescale_absorption.")
      .def_rw("face_material", &rad::MaterialTable::face_material,
              "(Nf,) per-face row index into `properties`, or -1.")
      .def_rw("face_active", &rad::MaterialTable::face_active,
              "(Nf,) per-face emission/reception activity.")
      .def("num_materials",
           [](const rad::MaterialTable& t) { return t.num_materials(); },
           "Number of distinct materials (rows of `properties`).")
      .def("num_faces",
           [](const rad::MaterialTable& t) { return t.num_faces(); },
           "Number of faces (rows of `face_material`).");

  // One solar snapshot. Everything above a single snapshot (orbits, dates,
  // eclipse sequencing) belongs to the pure-Python layer.
  nb::class_<rad::SolarState>(m, "SolarState",
                              "One solar-illumination snapshot: a parallel "
                              "sun (direction + irradiance).")
      .def(nb::init<>(), "Create a default (zero) solar state.")
      .def(
          "__init__",
          [](rad::SolarState* self, Vector3D direction, double irradiance) {
            new (self) rad::SolarState{std::move(direction), irradiance};
          },
          "direction"_a, "irradiance"_a = 0.0,
          "Build a sun snapshot from the world-frame sun->spacecraft "
          "direction (normalized internally) and the irradiance in W/m^2.")
      .def_rw("direction", &rad::SolarState::direction,
              "World-frame direction pointing sun -> spacecraft.")
      .def_rw("irradiance", &rad::SolarState::irradiance,
              "W/m^2 at the spacecraft (the solar constant for this "
              "snapshot).");

  // ---- settings -----------------------------------------------------------
  // nanobind converts each keyword default to Python when the signature is
  // defined, so a local is enough to feed them.
  const rad::TraceSettings trace_defaults{};
  nb::class_<rad::TraceSettings>(
      m, "TraceSettings",
      "Monte-Carlo trace control. Accuracy is caller-driven: re-invoke the "
      "batch-additive accumulate calls until the reported statistics satisfy.")
      .def(nb::init<>(), "Create settings with the default values.")
      .def(
          "__init__",
          [](rad::TraceSettings* self, std::uint64_t rays_per_face,
             std::uint32_t seed, float energy_threshold,
             std::uint32_t max_bounces, bool normal_emission,
             rad::Sampler sampler,
             rad::SolarSource solar_source, rad::SolarDiffuse solar_diffuse,
             bool robust_offset) {
            // By field name: seed and max_bounces are both uint32_t, so a
            // reorder of the core struct must fail to compile, not swap them.
            new (self) rad::TraceSettings{.rays_per_face = rays_per_face,
                                          .seed = seed,
                                          .energy_threshold = energy_threshold,
                                          .max_bounces = max_bounces,
                                          .normal_emission = normal_emission,
                                          .sampler = sampler,
                                          .solar_source = solar_source,
                                          .solar_diffuse = solar_diffuse,
                                          .robust_offset = robust_offset};
          },
          // The keyword defaults are the core's, so TraceSettings(seed=1)
          // and TraceSettings() differ only in the seed.
          "rays_per_face"_a = trace_defaults.rays_per_face,
          "seed"_a = trace_defaults.seed,
          "energy_threshold"_a = trace_defaults.energy_threshold,
          "max_bounces"_a = trace_defaults.max_bounces,
          "normal_emission"_a = trace_defaults.normal_emission,
          "sampler"_a = trace_defaults.sampler,
          "solar_source"_a = trace_defaults.solar_source,
          "solar_diffuse"_a = trace_defaults.solar_diffuse,
          "robust_offset"_a = trace_defaults.robust_offset,
          "Build trace settings.")
      .def_rw("rays_per_face", &rad::TraceSettings::rays_per_face,
              "Rays per emitting face, per accumulate() call.")
      .def_rw("seed", &rad::TraceSettings::seed,
              "Deterministic seed; batches use seed + batch_index.")
      .def_rw("energy_threshold", &rad::TraceSettings::energy_threshold,
              "MCRT ray-kill energy cutoff (exchange kernels).")
      .def_rw("max_bounces", &rad::TraceSettings::max_bounces,
              "Hard safety bound on the bounce loop.")
      .def_rw("normal_emission", &rad::TraceSettings::normal_emission,
              "Emit along the face normal instead of the cosine-weighted "
              "hemisphere (the legacy `_Nodes` mode; vf/exchange only).")
      .def_rw("sampler", &rad::TraceSettings::sampler,
              "Emission sampling: Sampler.Random (default) or Sampler.Sobol.")
      .def_rw("solar_source", &rad::TraceSettings::solar_source,
              "Solar ray origin: SolarSource.FaceSamples (default), "
              "SolarSource.SunPlane (rays_per_face is then the total) or "
              "SolarSource.SunGrid (at least that many cells, one ray each).")
      .def_rw("solar_diffuse", &rad::TraceSettings::solar_diffuse,
              "Solar kernel: SolarDiffuse.Trace (default) follows the light "
              "surfaces reflect diffusely, SolarDiffuse.Tally adds it up per "
              "face in SolarResult.diffuse instead.")
      .def_rw("robust_offset", &rad::TraceSettings::robust_offset,
              "Rays leave surfaces by the ULP offset of Waechter & Binder "
              "(15 to 30 um near 1 m) instead of the default push of 16 "
              "float steps of the largest coordinate (about 2 um near 1 m).");

  // Before AccumConfig: it appears there as a default argument value, and
  // nanobind converts a default to Python when the signature is defined rather
  // than when it is called.
  nb::class_<rad::TriangulationConfig>(
      m, "TriangulationConfig",
      "How a matrix result reconciles the two directions of each face pair.")
      .def(nb::init<>(), "Create the default (RayDensity, 0.4) configuration.")
      .def(
          "__init__",
          [](rad::TriangulationConfig* self, rad::TriangulationMode mode,
             double exponent, bool keep_full_matrix, bool area_weights) {
            new (self) rad::TriangulationConfig{mode, exponent,
                                                keep_full_matrix, area_weights};
          },
          "mode"_a = rad::TriangulationMode::RayDensity, "exponent"_a = 0.4,
          "keep_full_matrix"_a = false, "area_weights"_a = false,
          "Build a triangulation configuration.")
      .def_rw("mode", &rad::TriangulationConfig::mode,
              "Which combination rule to apply.")
      .def_rw("exponent", &rad::TriangulationConfig::exponent,
              "RayDensity only; must be > 0. 1.0 reduces the weight to "
              "inverse-variance weighting.")
      .def_rw("keep_full_matrix", &rad::TriangulationConfig::keep_full_matrix,
              "Also keep the raw, untriangulated matrix (both triangles) "
              "alongside the combined upper triangle. Doubles the result "
              "memory; for debugging a model, not for production runs.")
      .def_rw("area_weights", &rad::TriangulationConfig::area_weights,
              "RayDensity only. False: the weight's u = A_i/N_i reads the rays "
              "each face emitted. True: the mean rays of the emitting faces, "
              "so the weight follows the areas alone and an uneven ray "
              "allocation changes the noise of the result, not its "
              "expectation. The same weights on a uniform trace.");

  // Before AccumConfig, for the same reason as TriangulationConfig.
  nb::class_<rad::CouplingCutoff>(
      m, "CouplingCutoff",
      "Removal of the weakest face couplings: each face ranks its couplings "
      "by magnitude and gives up the smallest ones against a budget of "
      "`fraction` times their sum. The space, inactive and lost columns are "
      "never ranked or removed. Off while `fraction` is 0.")
      .def(nb::init<>(), "Create the default configuration (off).")
      .def(
          "__init__",
          [](rad::CouplingCutoff* self, double fraction,
             rad::CutoffLimit limit, rad::CutoffPairRule pair_rule,
             rad::CutoffRemainder remainder, rad::CutoffStage stage) {
            new (self) rad::CouplingCutoff{fraction, limit, pair_rule,
                                           remainder, stage};
          },
          "fraction"_a = 0.0, "limit"_a = rad::CutoffLimit::AtMost,
          "pair_rule"_a = rad::CutoffPairRule::EitherFace,
          "remainder"_a = rad::CutoffRemainder::Lost,
          "stage"_a = rad::CutoffStage::BeforeCombining,
          "Build a cut-off configuration.")
      .def_rw("fraction", &rad::CouplingCutoff::fraction,
              "Share of each face's coupling sum that may be removed, in "
              "[0, 1); 0 turns the cut-off off.")
      .def_rw("limit", &rad::CouplingCutoff::limit,
              "Whether the coupling that crosses the budget is kept "
              "(AtMost) or removed too (AtLeast).")
      .def_rw("pair_rule", &rad::CouplingCutoff::pair_rule,
              "AfterCombining: whether one face's mark removes a coupling "
              "(EitherFace) or both faces must mark it (BothFaces).")
      .def_rw("remainder", &rad::CouplingCutoff::remainder,
              "AfterCombining: where the removed value is booked.")
      .def_rw("stage", &rad::CouplingCutoff::stage,
              "Whether faces rank their own estimates before the two "
              "estimates of a pair are combined (BeforeCombining, the "
              "default) or the combined couplings (AfterCombining). "
              "cut_couplings() always works after combining.");

  nb::class_<rad::AccumConfig>(
      m, "AccumConfig",
      "Accumulator configuration: layout, tile height, readback sparsity "
      "threshold, triangulation rule and coupling cut-off.")
      .def(nb::init<>(), "Create the default (Dense) configuration.")
      .def(
          "__init__",
          [](rad::AccumConfig* self, rad::AccumLayout layout,
             std::uint32_t tile_rows, double sparse_threshold,
             rad::TriangulationConfig triangulation,
             rad::CouplingCutoff cutoff) {
            new (self) rad::AccumConfig{layout, tile_rows, sparse_threshold,
                                        triangulation, cutoff};
          },
          "layout"_a = rad::AccumLayout::Dense, "tile_rows"_a = 0,
          "sparse_threshold"_a = 0.0,
          "triangulation"_a = rad::TriangulationConfig{},
          "cutoff"_a = rad::CouplingCutoff{},
          "Build an accumulator configuration.")
      .def_rw("layout", &rad::AccumConfig::layout, "Dense or Tiled.")
      .def_rw("tile_rows", &rad::AccumConfig::tile_rows,
              "Tiled only; row-block height (0 is invalid, must be set).")
      .def_rw("sparse_threshold", &rad::AccumConfig::sparse_threshold,
              "Drop result entries with abs(value) <= threshold (0 keeps any "
              "nonzero). The comparison is on the INTENSIVE value and happens "
              "AFTER the two directions are combined, so a pair is dropped "
              "only when both directions are negligible. Row sums and "
              "statistics are computed BEFORE thresholding, so "
              "closure/conservation accounting stays exact.")
      .def_rw("triangulation", &rad::AccumConfig::triangulation,
              "Applies to the VF and the exchange accumulator alike.")
      .def_rw("cutoff", &rad::AccumConfig::cutoff,
              "Coupling cut-off of the VF and the exchange matrix; off by "
              "default. It ranks the accumulator's rows, which are faces, "
              "whatever their node (as ESATAN-TMS does); cut_couplings() on a "
              "node matrix removes whole node couplings instead.");

  // ---- escape-direction tally ---------------------------------------------
  // Before the exchange accumulators: their constructors take an
  // EscapeTallyConfig as a default argument value.
  nb::class_<rad::EscapeTallyConfig>(
      m, "EscapeTallyConfig",
      "Escape-direction tally of an exchange accumulator. Besides adding the "
      "energy a path carries out of the scene to its row's space column, the "
      "trace bins it by the direction it leaves in (scene frame) on a "
      "DirectionGrid: per row, the share of its emission that leaves through "
      "each cell of the sphere. By reciprocity that is what the row absorbs "
      "from a distant source in those directions, so the loads of a planet "
      "or of any other far-away radiance are a sum over the cells for any "
      "number of positions, without tracing again (ExchangeResult.escape).\n\n"
      "Memory (estimate_memory and estimate_node_memory count it): rows x "
      "resolution^2 u64 cells on the device (the accumulator's rows Dense, "
      "tile_rows Tiled), as much host-visible memory while they are read "
      "back, and Tiled a dense host row for each row something escapes from. "
      "Refused: a resolution above DirectionGrid.max_resolution, a buffer "
      "beyond a 32-bit cell index or the device's storage-buffer range (use "
      "Tiled or a coarser grid), a scene with a planet part, normal_emission "
      "traces, and the Metal backend, which does not trace it yet.")
      .def(
          "__init__",
          [](rad::EscapeTallyConfig* self, std::uint32_t resolution) {
            new (self) rad::EscapeTallyConfig{resolution};
          },
          "resolution"_a = 0,
          "Build a tally configuration; resolution 0 (the default) traces no "
          "tally.")
      .def_rw("resolution", &rad::EscapeTallyConfig::resolution,
              "Cells per side of the grid: resolution^2 cells of solid angle "
              "4 pi / resolution^2 each (64: 4096 cells of about 3.2 "
              "degrees). 0 traces no tally, and the exchange kernel then runs "
              "as it does without one. At most DirectionGrid.max_resolution.");

  auto direction_grid = nb::class_<rad::DirectionGrid>(
      m, "DirectionGrid",
      "The direction grid of the escape-direction tally: the unit sphere cut "
      "into resolution x resolution cells of EQUAL solid angle, 4 pi / "
      "resolution^2 each.\n\n"
      "The sphere is folded onto the square [-1, 1]^2 by the equal-area "
      "octahedral map: the upper hemisphere (z >= 0) fills the diamond |u| + "
      "|v| <= 1 and the lower one the four corners outside it; in each "
      "octant the distance |u| + |v| from the centre (2 minus it below the "
      "equator) is sqrt(1 - |z|), and the share of it along v is the azimuth "
      "atan2(|y|, |x|) over pi / 2. The map's Jacobian is constant, so a "
      "uniform sub-grid of a cell's square samples the cell's directions "
      "uniformly. The cells of a resolution n are unions of 2 x 2 cells of "
      "resolution 2n. Cells are numbered row by row, bin = j * n + i, with i "
      "the column along u and j the row along v.\n\n"
      "The exchange kernel bins in single precision with the same formulas, "
      "so a direction within a few float roundings of a cell boundary may "
      "land in the neighbouring cell there.");
  direction_grid.attr("max_resolution") = rad::DirectionGrid::max_resolution;
  direction_grid
      .def(nb::init<std::uint32_t>(), "resolution"_a,
           "A grid of resolution x resolution cells; ValueError unless 1 <= "
           "resolution <= max_resolution.")
      .def("resolution", &rad::DirectionGrid::resolution,
           "Cells per side of the grid.")
      .def("num_bins", &rad::DirectionGrid::num_bins,
           "Number of cells, resolution^2.")
      .def("bin_solid_angle", &rad::DirectionGrid::bin_solid_angle,
           "Solid angle of every cell [sr].")
      .def("bin", &rad::DirectionGrid::bin, "direction"_a,
           "The cell a direction (any nonzero length, scene frame) falls in.")
      .def("center", &rad::DirectionGrid::center, "bin"_a,
           "The unit direction of the centre of a cell's square; IndexError "
           "for a bin outside the grid.")
      .def_static("square", &rad::DirectionGrid::square, "direction"_a,
                  "The point (u, v) of the square [-1, 1]^2 a direction (any "
                  "nonzero length) maps to.")
      .def_static("direction", &rad::DirectionGrid::direction, "square_u"_a,
                  "square_v"_a,
                  "The unit direction of a point of the square, u and v in "
                  "[-1, 1]: the inverse of square().")
      .def("__repr__", [](const rad::DirectionGrid& g) {
        return "<DirectionGrid resolution=" + std::to_string(g.resolution()) +
               ">";
      });

  // ---- results ------------------------------------------------------------
  nb::class_<rad::TraceStats>(
      m, "TraceStats",
      "Monte-Carlo convergence statistics carried by every result.")
      .def_ro("total_rays", &rad::TraceStats::total_rays, "Total rays traced.")
      .def_ro("rays_per_face", &rad::TraceStats::rays_per_face,
              "Cumulative rays per face across accumulate() calls.")
      .def_ro("mean_stderr", &rad::TraceStats::mean_stderr,
              "Mean per-entry standard-error estimate.")
      .def_ro("max_stderr", &rad::TraceStats::max_stderr,
              "Max per-entry standard-error estimate.")
      .def_ro("reciprocity_residual", &rad::TraceStats::reciprocity_residual,
              "Matrix results: the largest normalized disagreement of the two "
              "directions of a face pair, measured on the RAW estimates before "
              "they are combined — measured after, it would be zero by "
              "construction and would stop being the winding/parity check it "
              "exists to be.")
      .def_ro("lost_energy_fraction", &rad::TraceStats::lost_energy_fraction,
              "Exchange only: the mathematical residue (Russian-roulette "
              "balance, max_bounces cutoff). Absorption at inactive faces is "
              "its own bucket column, not part of this.")
      .def_prop_ro(
          "gpu_time_ns",
          [](const rad::TraceStats& s) {
            return static_cast<std::int64_t>(s.gpu_time.count());
          },
          "GPU trace time in nanoseconds.")
      .def_ro("cutoff_removed", &rad::TraceStats::cutoff_removed,
              "Matrix results: what the coupling cut-off took out, 0 while "
              "it is off. BeforeCombining: the face estimates given up (a "
              "pair both faces gave up counts twice); AfterCombining: the "
              "stored couplings removed.")
      .def_ro("cutoff_removed_total", &rad::TraceStats::cutoff_removed_total,
              "Matrix results: the sum of what cutoff_removed counts, each "
              "estimate in its own face's terms.");

  nb::class_<rad::VfResult>(
      m, "VfResult",
      "Geometric view-factor result: the VF matrix, row sums and statistics.")
      .def_prop_ro(
          "vf", [](const rad::VfResult& r) { return r.vf; },
          "View-factor matrix as a scipy.sparse.csr_matrix, Nf x (Nf + "
          "num_virtual_columns); the view to space is the space bucket column, "
          "not a row deficit.\n\n"
          "The stored value is the SYMMETRIC, EXTENSIVE G_ij = A_i F_ij = A_j "
          "F_ji (m^2), and only the UPPER TRIANGLE of the real face columns is "
          "kept, matching the coupling convention. Both view factors come back "
          "from the face areas as F_ij = G_ij/A_i and F_ji = G_ij/A_j. The "
          "three bucket columns are always to the right of the diagonal and "
          "pass through untriangulated.")
      .def_prop_ro(
          "full_vf",
          [](const rad::VfResult& r) -> std::optional<rad::SparseMatrix> {
            return r.full_vf;
          },
          "The raw, untriangulated G with BOTH triangles, or None unless "
          "TriangulationConfig.keep_full_matrix asked for it. Entry (i, j) "
          "holds A_i F_ij and entry (j, i) holds A_j F_ji, so the two "
          "independent estimates of the same coupling can be compared "
          "directly.")
      .def_prop_ro(
          "row_sums",
          [](const rad::VfResult& r) -> Eigen::Ref<const Eigen::VectorXd> {
            return r.row_sums;
          },
          nb::rv_policy::reference_internal,
          "Per-row sums (Nf,) over ALL columns of the RAW estimate, before "
          "combining and before thresholding — exactly 1 for rows that "
          "emitted, i.e. the closure check. Deliberately not the row sums of "
          "`vf`, which mean nothing of the kind once only one triangle is "
          "stored.")
      .def_prop_ro(
          "stats",
          [](const rad::VfResult& r) -> const rad::TraceStats& {
            return r.stats;
          },
          nb::rv_policy::reference_internal, "TraceStats for this result.");

  nb::class_<rad::ExchangeResult>(
      m, "ExchangeResult",
      "Multi-bounce MCRT exchange-factor result for one radiation band.")
      .def_ro("band", &rad::ExchangeResult::band,
              "The band the factors were traced for.")
      .def_prop_ro(
          "factors", [](const rad::ExchangeResult& r) { return r.factors; },
          "Exchange-factor matrix as a scipy.sparse.csr_matrix, Nf x (Nf + "
          "num_virtual_columns), same shape and convention as VfResult.vf: the "
          "UPPER TRIANGLE of the symmetric, extensive H_ij = A_i eps_i B_ij = "
          "A_j eps_j B_ji (m^2), which is what actually transports heat and "
          "what the node-level GR is built from. Both absorption factors come "
          "back as B_ij = H_ij/(A_i eps_i) and B_ji = H_ij/(A_j eps_j).")
      .def_prop_ro(
          "full_factors",
          [](const rad::ExchangeResult& r) -> std::optional<rad::SparseMatrix> {
            return r.full_factors;
          },
          "The raw, untriangulated INTENSIVE B with BOTH triangles, or None "
          "unless TriangulationConfig.keep_full_matrix asked for it. "
          "Intensive rather than extensive on purpose: a face with eps = 0 in "
          "the traced band makes H non-invertible, so the debugging matrix "
          "carries the form that cannot be reconstructed.")
      .def_prop_ro(
          "escape",
          [](const rad::ExchangeResult& r) -> std::optional<rad::SparseMatrix> {
            return r.escape;
          },
          "The escape-direction tally as a scipy.sparse.csr_matrix, or None "
          "unless the accumulator traced one (EscapeTallyConfig). Rows are "
          "the faces, columns the resolution^2 cells of the DirectionGrid, "
          "and entry (i, b) is A_i eps_i times the share of face i's emission "
          "that left the scene through cell b (m^2), eps the traced band's "
          "absorptivity (alpha_sol in the solar band): the space column's "
          "scaling, so a row sums to the space column (under "
          "ConstrainedLeastSquares, whose projection moves the stored space "
          "column, each row is scaled to sum to the stored one). Directions "
          "are those the paths leave in, scene frame: from the spacecraft "
          "toward what lies that way.\n\n"
          "By reciprocity, a distant radiance L (W m^-2 sr^-1) in the traced "
          "band arriving from those directions is absorbed by face i at "
          "Q_i = pi * sum_b escape(i, b) * Lbar_b, with Lbar_b the mean of L "
          "over the whole cell: at a planet's limb the covered fraction of "
          "the cell times the radiance there, not a test of the cell's "
          "centre. The fold takes a cell's escapes as spread evenly over it; "
          "the error left is second order in the cell size while the disc "
          "spans many cells and first order once it is a few cells wide. "
          "Its Monte-Carlo noise, about sqrt((1 - F) / (F rays)) of the load "
          "for a black face of view factor F to the source, is shared by "
          "every position the tally serves.")
      .def_prop_ro(
          "stats",
          [](const rad::ExchangeResult& r) -> const rad::TraceStats& {
            return r.stats;
          },
          nb::rv_policy::reference_internal, "TraceStats for this result.");

  nb::class_<rad::NodeExchangeResult>(
      m, "NodeExchangeResult",
      "The exchange result summed to nodes while it was traced "
      "(NodeExchangeAccumulator).")
      .def_ro("band", &rad::NodeExchangeResult::band,
              "The band the factors were traced for.")
      .def_prop_ro(
          "nodes",
          [](const rad::NodeExchangeResult& r) {
            return Eigen::VectorXi(Eigen::Map<const Eigen::VectorXi>(
                r.nodes.data(), static_cast<Eigen::Index>(r.nodes.size())));
          },
          "Node numbers labelling the rows and node columns: "
          "aggregate_nodes(node_numbers).")
      .def_prop_ro(
          "factors",
          [](const rad::NodeExchangeResult& r) { return r.factors; },
          "scipy.sparse.csr_matrix, n x (n + num_node_virtual_columns): the "
          "UPPER TRIANGLE of the node couplings H_mn (m^2), ExchangeResult's H "
          "summed over the face pairs of each node pair - what "
          "aggregate_matrix makes of the face result, up to float rounding - "
          "without the node diagonal; then per node its space, inactive, lost "
          "and unassigned columns.")
      .def_ro("intra_node_total", &rad::NodeExchangeResult::intra_node_total,
              "Total left out on the node diagonal (faces of one node), as "
              "AggregateResult reports it.")
      .def_prop_ro(
          "stats",
          [](const rad::NodeExchangeResult& r) -> const rad::TraceStats& {
            return r.stats;
          },
          nb::rv_policy::reference_internal,
          "TraceStats for this result (no per-entry standard errors or "
          "reciprocity residual: those are face-pair quantities).")
      .def_prop_ro(
          "escape",
          [](const rad::NodeExchangeResult& r)
              -> std::optional<rad::SparseMatrix> { return r.escape; },
          "The escape-direction tally in node rows as a "
          "scipy.sparse.csr_matrix, or None unless the accumulator traced "
          "one (EscapeTallyConfig): rows are `nodes`, columns the cells of "
          "the DirectionGrid, entry (n, b) the sum over the faces of node n "
          "of ExchangeResult.escape's (i, b), up to float rounding as "
          "`factors`. A row sums to the node's space column, and Q_n = pi * "
          "sum_b escape(n, b) * Lbar_b as there.");

  nb::class_<rad::SolarResult>(
      m, "SolarResult",
      "Per-face absorbed solar power in WATTS (extensive): node mapping "
      "is a plain per-node sum, flux is watts / face area.")
      .def_prop_ro(
          "direct",
          [](const rad::SolarResult& r) -> Eigen::Ref<const Eigen::VectorXd> {
            return r.direct;
          },
          nb::rv_policy::reference_internal,
          "(Nf,) W absorbed from direct illumination.")
      .def_prop_ro(
          "total",
          [](const rad::SolarResult& r) -> Eigen::Ref<const Eigen::VectorXd> {
            return r.total;
          },
          nb::rv_policy::reference_internal,
          "(Nf,) W absorbed including reflections.")
      .def_prop_ro(
          "diffuse",
          [](const rad::SolarResult& r) -> Eigen::Ref<const Eigen::VectorXd> {
            return r.diffuse;
          },
          nb::rv_policy::reference_internal,
          "(Nf,) W each face reflects diffusely, which the trace did not "
          "follow (SolarDiffuse.Tally; empty otherwise). total leaves it "
          "out: add absorb_diffuse_sources of it.")
      .def_prop_ro(
          "stats",
          [](const rad::SolarResult& r) -> const rad::TraceStats& {
            return r.stats;
          },
          nb::rv_policy::reference_internal, "TraceStats for this result.");

  // ---- memory sizing ------------------------------------------------------
  nb::class_<rad::MemoryEstimate>(
      m, "MemoryEstimate",
      "Exact byte requirements of an accumulator configuration; the Python "
      "layer weighs these against Device.memory_budget() to pick a layout.")
      .def_ro("gpu_bytes_dense", &rad::MemoryEstimate::gpu_bytes_dense,
              "Full Nf x (Nf + virtual columns) accumulator, sized for the u64 "
              "exchange cells (vf counting cells take half).")
      .def_ro("gpu_bytes_per_tile_row",
              &rad::MemoryEstimate::gpu_bytes_per_tile_row,
              "One row of the tiled block scratch.")
      .def_ro("gpu_bytes_scene", &rad::MemoryEstimate::gpu_bytes_scene,
              "Resident scene cost: geometry, acceleration structures, tables.")
      .def_ro("host_bytes_block", &rad::MemoryEstimate::host_bytes_block,
              "One readback block for the configured layout.")
      .def_ro("gpu_bytes_escape", &rad::MemoryEstimate::gpu_bytes_escape,
              "Escape-direction tally cells on the device: rows x "
              "resolution^2 x 8 B with the layout's rows (all of them Dense, "
              "tile_rows Tiled); 0 without a tally.")
      .def_ro("host_bytes_escape_readback",
              &rad::MemoryEstimate::host_bytes_escape_readback,
              "The host-visible staging buffer of one read of the tally "
              "cells, as large as they are, held only while a result (Dense) "
              "or a block (Tiled) is read.")
      .def_ro("host_bytes_escape_rows",
              &rad::MemoryEstimate::host_bytes_escape_rows,
              "Tiled, at most: one dense host row of resolution^2 x 8 B for "
              "each row something escapes from; 0 Dense.");

  // ---- scene + accumulator ------------------------------------------------
  nb::class_<rad::RadiativeScene>(
      m, "RadiativeScene",
      "The stateful engine ('build once, compute many'): uploads geometry + "
      "materials, builds acceleration structures, traces batch-additively.")
      .def(
          "__init__",
          [](rad::RadiativeScene* self, rad::Device& device,
             std::vector<rad::ScenePart> parts, rad::MaterialTable materials) {
            new (self) rad::RadiativeScene(device, std::move(parts),
                                           std::move(materials));
          },
          "device"_a, "parts"_a, "materials"_a, nb::keep_alive<1, 2>(),
          "Build a scene on `device` (which must outlive the scene) from the "
          "parts and material table.")
      .def("set_part_transform", &rad::RadiativeScene::set_part_transform,
           "part_id"_a, "world_transform"_a,
           "Replace one part's world placement; call commit() afterwards.")
      .def("commit", &rad::RadiativeScene::commit,
           "Rebuild the instance structure after transform changes (cheap).")
      .def(
          "accumulate_vf",
          [](rad::RadiativeScene& self, rad::VfAccumulator& acc,
             const rad::TraceSettings& settings,
             const std::vector<std::uint32_t>& emitters) {
            self.accumulate_vf(acc, settings,
                               std::span<const std::uint32_t>(emitters));
          },
          "acc"_a, "settings"_a, "emitters"_a = std::vector<std::uint32_t>{},
          nb::call_guard<nb::gil_scoped_release,
                         pycanha::bindings::utils::LogDrainGuard>(),
          "Trace settings.rays_per_face rays per emitting face and ADD the "
          "first-hit counts into `acc`. Empty `emitters` => all active faces "
          "emit. Releases the GIL while the GPU works.")
      .def(
          "accumulate_exchange",
          [](rad::RadiativeScene& self, rad::ExchangeAccumulator& acc,
             const rad::TraceSettings& settings,
             const std::vector<std::uint32_t>& emitters) {
            self.accumulate_exchange(acc, settings,
                                     std::span<const std::uint32_t>(emitters));
          },
          "acc"_a, "settings"_a, "emitters"_a = std::vector<std::uint32_t>{},
          nb::call_guard<nb::gil_scoped_release,
                         pycanha::bindings::utils::LogDrainGuard>(),
          "Multi-bounce MCRT exchange factors for the accumulator's band "
          "(fixed at accumulator construction), ADDED into `acc`. Same "
          "emitter semantics as accumulate_vf. Releases the GIL.")
      .def(
          "accumulate_exchange",
          [](rad::RadiativeScene& self, rad::NodeExchangeAccumulator& acc,
             const rad::TraceSettings& settings,
             const std::vector<std::uint32_t>& emitters) {
            self.accumulate_exchange(acc, settings,
                                     std::span<const std::uint32_t>(emitters));
          },
          "acc"_a, "settings"_a, "emitters"_a = std::vector<std::uint32_t>{},
          nb::call_guard<nb::gil_scoped_release,
                         pycanha::bindings::utils::LogDrainGuard>(),
          "The same trace summed to nodes as it goes, ADDED into a "
          "NodeExchangeAccumulator. Emitters in no node are skipped; every "
          "batch must name the same emitters. Releases the GIL.")
      .def(
          "accumulate_solar",
          [](rad::RadiativeScene& self, const rad::SolarState& sun,
             rad::SolarAccumulator& acc, const rad::TraceSettings& settings) {
            self.accumulate_solar(sun, acc, settings);
          },
          "sun"_a, "acc"_a, "settings"_a,
          nb::call_guard<nb::gil_scoped_release,
                         pycanha::bindings::utils::LogDrainGuard>(),
          "Direct + reflected solar absorption for one sun snapshot, ADDED "
          "into `acc`. Every batch in one accumulator must use the same "
          "SolarState (only the seed varies); a different sun needs a fresh "
          "accumulator. Releases the GIL.")
      .def("update_materials", &rad::RadiativeScene::update_materials,
           "materials"_a,
           "Replace the optical properties WITHOUT rebuilding geometry "
           "(BOL/EOL swaps, sensitivity overrides): the new table must keep "
           "the same face_material mapping and activity.")
      .def("num_faces", &rad::RadiativeScene::num_faces,
           "Total faces (rows/cols of every result matrix).")
      .def("materials", &rad::RadiativeScene::materials,
           nb::rv_policy::reference_internal, "The scene's MaterialTable.")
      .def(
          "face_areas",
          [](const rad::RadiativeScene& self) {
            const std::span<const double> areas = self.face_areas();
            return Eigen::VectorXd(
                Eigen::Map<const Eigen::VectorXd>(areas.data(),
                                                  static_cast<Eigen::Index>(
                                                      areas.size())));
          },
          "Per-face mesh areas (Nf,); the two faces of a pair share the "
          "pair area.");

  nb::class_<rad::VfAccumulator>(
      m, "VfAccumulator",
      "Owns the GPU counting buffer for view factors; batch-additive across "
      "accumulate_vf calls.")
      .def(
          "__init__",
          [](rad::VfAccumulator* self, const rad::RadiativeScene& scene,
             rad::AccumConfig config) {
            new (self) rad::VfAccumulator(scene, config);
          },
          "scene"_a, "config"_a = rad::AccumConfig{}, nb::keep_alive<1, 2>(),
          "Allocate an accumulator for `scene` (Dense by default).")
      .def("reset", &rad::VfAccumulator::reset,
           "Clear all accumulated counts.")
      .def("result", &rad::VfAccumulator::result,
           "Read back + normalize into a VfResult (callable repeatedly).");

  nb::class_<rad::ExchangeAccumulator>(
      m, "ExchangeAccumulator",
      "Owns the GPU fixed-point energy cells for exchange factors; the band "
      "is fixed at construction (mixing bands in one matrix is meaningless).")
      .def(
          "__init__",
          [](rad::ExchangeAccumulator* self, const rad::RadiativeScene& scene,
             rad::Band band, rad::AccumConfig config,
             rad::EscapeTallyConfig escape) {
            new (self) rad::ExchangeAccumulator(scene, band, config, escape);
          },
          "scene"_a, "band"_a, "config"_a = rad::AccumConfig{},
          "escape"_a = rad::EscapeTallyConfig{}, nb::keep_alive<1, 2>(),
          "Allocate an accumulator for `scene` in `band` (Dense by default). "
          "`escape` with a nonzero resolution also tallies the escaping "
          "energy by direction (ExchangeResult.escape), in the same layout "
          "and with the same guarantees. ValueError for a resolution above "
          "DirectionGrid.max_resolution, for a tally whose cell index would "
          "not fit the kernel's 32 bits or whose buffer exceeds the device's "
          "storage-buffer range (then use the Tiled layout or a coarser "
          "grid), for a scene with a planet part and on the Metal backend, "
          "which does not trace it yet; accumulate_exchange refuses a "
          "normal_emission trace into a tally.")
      .def("reset", &rad::ExchangeAccumulator::reset,
           "Clear all accumulated energy.")
      .def("result", &rad::ExchangeAccumulator::result,
           "Read back + normalize into an ExchangeResult (callable "
           "repeatedly).")
      .def("conservation_error", &rad::ExchangeAccumulator::conservation_error,
           "Max over rows of abs(full row sum - rays * scale) in raw "
           "fixed-point units. Zero by construction, so a nonzero value means "
           "a broken kernel, not Monte-Carlo noise. With an escape tally, "
           "also the max over rows of abs(tally row sum - space cell), zero "
           "by construction as well.");

  nb::class_<rad::NodeExchangeAccumulator>(
      m, "NodeExchangeAccumulator",
      "Exchange factors summed to nodes while they are traced: node x node "
      "cells on the GPU instead of face x face, so memory follows the node "
      "pairs and does not grow with the rays. The result is the face result "
      "summed by aggregate_matrix, up to float rounding. Every batch must "
      "trace the same emitters with the same rays for each; TriangulationMode "
      "None or RayDensity; keep_full_matrix off. Vulkan only.")
      .def(
          "__init__",
          [](rad::NodeExchangeAccumulator* self,
             const rad::RadiativeScene& scene, rad::Band band,
             const Eigen::VectorXi& node_numbers, rad::AccumConfig config,
             rad::EscapeTallyConfig escape) {
            new (self) rad::NodeExchangeAccumulator(
                scene, band,
                std::span<const NodeNum>(
                    node_numbers.data(),
                    static_cast<std::size_t>(node_numbers.size())),
                config, escape);
          },
          "scene"_a, "band"_a, "node_numbers"_a,
          "config"_a = rad::AccumConfig{},
          "escape"_a = rad::EscapeTallyConfig{}, nb::keep_alive<1, 2>(),
          "Allocate a node accumulator for `scene` in `band`. node_numbers: "
          "one per scene face, -1 (NO_NODE) for a face in no node, as "
          "aggregate_matrix takes them. Layout Dense (node x node on the "
          "card) by default, or Tiled over node rows. escape (optional): "
          "the escape-direction tally in node rows "
          "(NodeExchangeResult.escape).")
      .def("reset", &rad::NodeExchangeAccumulator::reset,
           "Clear all accumulated energy and the emitter set.")
      .def("result", &rad::NodeExchangeAccumulator::result,
           "Read back + sum into a NodeExchangeResult (callable repeatedly).")
      .def("escape_balance_error",
           &rad::NodeExchangeAccumulator::escape_balance_error,
           "With an escape tally, the max over node rows of abs(tally row "
           "sum - space cell) in raw fixed-point units: zero by construction, "
           "so a nonzero value means a broken kernel. Zero without a tally.");

  nb::class_<rad::SolarAccumulator>(
      m, "SolarAccumulator",
      "Owns the per-face direct/total solar energy vectors (the solar "
      "kernel is O(Nf): no matrix, no layout choice).")
      .def(
          "__init__",
          [](rad::SolarAccumulator* self, const rad::RadiativeScene& scene) {
            new (self) rad::SolarAccumulator(scene);
          },
          "scene"_a, nb::keep_alive<1, 2>(),
          "Allocate a solar accumulator for `scene`.")
      .def("reset", &rad::SolarAccumulator::reset,
           "Clear all accumulated energy.")
      .def("result", &rad::SolarAccumulator::result,
           "Read back into a SolarResult in watts (callable repeatedly).");

  m.def("estimate_memory", &rad::estimate_memory, "scene"_a,
        "config"_a = rad::AccumConfig{}, "escape"_a = rad::EscapeTallyConfig{},
        "Byte requirements of `config` on `scene`, so a run can fail fast "
        "with a clear message instead of exhausting device memory mid-trace; "
        "with `escape`, the escape-direction tally's too.");
  m.def("estimate_node_memory", &rad::estimate_node_memory, "scene"_a,
        "num_nodes"_a, "config"_a = rad::AccumConfig{},
        "escape"_a = rad::EscapeTallyConfig{},
        "The same for a NodeExchangeAccumulator over `num_nodes` nodes: its "
        "rows are nodes and its row stride num_nodes + 1 + "
        "num_virtual_columns.");

  // ---- CPU Gebhart services ----------------------------------------------
  // Both solves read the VF matrix in the form VfResult stores it: the upper
  // triangle of the symmetric, extensive G. Face areas are therefore required —
  // recovering the two view factors from one stored entry is exactly
  // F_ij = G_ij/A_i and F_ji = G_ij/A_j. A stored entry below the diagonal is
  // rejected rather than folded in: it would double-count the coupling it
  // duplicates.
  m.def(
      "gebhart_factors",
      [](const rad::SparseMatrix& vf, const Eigen::VectorXd& emissivity,
         const Eigen::VectorXd& face_areas, double space_fraction_policy) {
        return rad::gebhart_factors(
            vf, emissivity,
            std::span<const double>(
                face_areas.data(),
                static_cast<std::size_t>(face_areas.size())),
            space_fraction_policy);
      },
      "vf"_a, "emissivity"_a, "face_areas"_a, "space_fraction_policy"_a = 1.0,
      "Face-level Gebhart factors B = (I - F R)^-1 F E from a geometric VF "
      "matrix — the diffuse-gray fast path, no re-tracing and no GPU. The "
      "dense solve is limited to ~20k faces; use gebhart_node_factors "
      "above that. `space_fraction_policy` decides what a row deficit means: "
      "1.0 a real view to space, 0.0 renormalize the row (closed enclosure). "
      "Note that renormalizing partly undoes the reciprocity the stored matrix "
      "enforces; the two corrections pull against each other.\n\n"
      "The solve assumes each face re-emits what it reflects uniformly over "
      "its area, while accumulate_exchange re-emits from each hit point. On "
      "faces that are large compared with how fast their irradiation varies, "
      "the two differ by more than the ray noise. Refining the faces brings "
      "this result to the trace; the nodes can stay the same "
      "(node1_step = node2_step = 0).");

  m.def(
      "absorb_diffuse_sources",
      [](const rad::ExchangeResult& exchange,
         const rad::MaterialTable& materials, const Eigen::VectorXd& face_areas,
         const Eigen::VectorXd& sources) {
        return rad::absorb_diffuse_sources(
            exchange, materials,
            std::span<const double>(
                face_areas.data(),
                static_cast<std::size_t>(face_areas.size())),
            sources);
      },
      "exchange"_a, "materials"_a, "face_areas"_a, "sources"_a,
      "(Nf,) W each face absorbs of the light that faces send out "
      "diffusely (`sources`, W per face: SolarResult.diffuse of a "
      "SolarDiffuse.Tally trace), spread with an exchange result of the same "
      "scene in the light's band: Q_i = sum_j P_j H_ij / (A_j a_j). "
      "`materials` and `face_areas` are the scene's (scene.materials(), "
      "scene.face_areas()). It takes a face to send out what it reflects "
      "diffusely evenly over its area, as the exchange trace emits; on a "
      "face partly in shade the shares differ from a traced reflection, "
      "less the finer the faces. Refused: a source on a face that absorbs "
      "nothing in the band.");

  m.def(
      "absorb_diffuse_sources",
      [](const rad::SparseMatrix& factors, rad::Band band,
         const rad::MaterialTable& materials, const Eigen::VectorXd& face_areas,
         const Eigen::VectorXd& sources) {
        rad::ExchangeResult exchange;
        exchange.band = band;
        exchange.factors = factors;
        return rad::absorb_diffuse_sources(
            exchange, materials,
            std::span<const double>(
                face_areas.data(),
                static_cast<std::size_t>(face_areas.size())),
            sources);
      },
      "factors"_a, "band"_a, "materials"_a, "face_areas"_a, "sources"_a,
      "The same from an exchange matrix in ExchangeResult.factors' form (the "
      "upper triangle of H, Nf x Nf or Nf x (Nf + num_virtual_columns)) "
      "and the band it was traced in.");

  m.def(
      "gebhart_node_factors",
      [](const rad::SparseMatrix& vf, const Eigen::VectorXd& emissivity,
         const Eigen::VectorXi& node_numbers, const Eigen::VectorXd& face_areas,
         double space_fraction_policy) {
        return rad::gebhart_node_factors(
            vf, emissivity,
            std::span<const NodeNum>(node_numbers.data(),
                                     static_cast<std::size_t>(
                                         node_numbers.size())),
            std::span<const double>(face_areas.data(),
                                    static_cast<std::size_t>(
                                        face_areas.size())),
            space_fraction_policy);
      },
      "vf"_a, "emissivity"_a, "node_numbers"_a, "face_areas"_a,
      "space_fraction_policy"_a = 1.0,
      "Node-level Gebhart GR matrix (m^2) for ANY model size: one sparse "
      "factorization plus one solve per node instead of a dense inverse. "
      "Rows/cols are indexed by position in aggregate_nodes(node_numbers).\n\n"
      "The solve assumes each face re-emits what it reflects uniformly over "
      "its area, while accumulate_exchange re-emits from each hit point. On "
      "faces that are large compared with how fast their irradiation varies, "
      "the two differ by more than the ray noise. Refining the faces brings "
      "this result to the trace; the nodes can stay the same "
      "(node1_step = node2_step = 0).");

  // ---- CPU aggregation services ------------------------------------------
  m.def(
      "aggregate_nodes",
      [](const Eigen::VectorXi& node_numbers) {
        const std::vector<NodeNum> nodes = rad::aggregate_nodes(
            std::span<const NodeNum>(node_numbers.data(),
                                     static_cast<std::size_t>(
                                         node_numbers.size())));
        return Eigen::VectorXi(
            Eigen::Map<const Eigen::VectorXi>(nodes.data(),
                                              static_cast<Eigen::Index>(
                                                  nodes.size())));
      },
      "node_numbers"_a,
      "Sorted unique node numbers with NO_NODE (-1) removed — the row/col "
      "labels of the aggregated outputs.");

  nb::class_<rad::AggregateResult>(
      m, "AggregateResult",
      "A face->node reduction: the node matrix plus what the reduction could "
      "not carry over.")
      .def_prop_ro(
          "matrix", [](const rad::AggregateResult& r) { return r.matrix; },
          "Node-level matrix as a scipy.sparse.csr_matrix, rows/cols indexed "
          "by position in aggregate_nodes().")
      .def_ro("intra_node_total", &rad::AggregateResult::intra_node_total,
              "Total dropped onto the node diagonal by the symmetric "
              "reduction: face pairs whose two faces belong to the same node. "
              "A node is isothermal by definition, so radiation it exchanges "
              "with itself transports no heat and the coupling network has no "
              "slot for it — but a large value means the node is not as "
              "isothermal as treating it as one node assumes. Always 0 for the "
              "row/column overload, which has no self-coupling to drop.");

  nb::class_<rad::CutoffSummary>(m, "CutoffSummary",
                                 "What cut_couplings() took out of a matrix.")
      .def_ro("removed", &rad::CutoffSummary::removed,
              "Stored couplings removed.")
      .def_ro("removed_total", &rad::CutoffSummary::removed_total,
              "Sum of their values, in the matrix's own unit.");

  m.def(
      "cut_couplings",
      [](rad::SparseMatrix matrix, const rad::CouplingCutoff& cutoff,
         Eigen::Index space_node) {
        const rad::CutoffSummary summary =
            rad::cut_couplings(matrix, cutoff, space_node);
        return std::make_pair(std::move(matrix), summary);
      },
      "matrix"_a, "cutoff"_a, "space_node"_a = -1,
      "Apply the coupling cut-off rule, at the AfterCombining stage whatever "
      "cutoff.stage says, to an upper-triangular coupling matrix and return "
      "(cut matrix, CutoffSummary); the argument is not changed. The matrix "
      "is either a VF or exchange result (rows x rows + "
      "3, the bucket columns never ranked, the removed value booked in the "
      "lost or space column) or a square node matrix, such as "
      "aggregate_matrix() returns, whose `space_node` row (when >= 0) is "
      "kept and receives the Space remainder. On a node matrix whole node "
      "couplings go or stay. Raises ValueError for a fraction outside [0, 1), an entry below the "
      "diagonal, a coupling that is not finite or a space_node that does not "
      "fit.");

  m.def(
      "aggregate_matrix",
      [](const rad::SparseMatrix& face_matrix,
         const Eigen::VectorXi& node_numbers) {
        return rad::aggregate_matrix(
            face_matrix,
            std::span<const NodeNum>(node_numbers.data(),
                                     static_cast<std::size_t>(
                                         node_numbers.size())));
      },
      "face_matrix"_a, "node_numbers"_a,
      "Face->node reduction of an EXTENSIVE (m^2) face matrix — the form a VF "
      "or exchange result stores — canonicalised into the upper triangle. It "
      "is a plain sum: there is no area weighting to apply, and applying one "
      "anyway yields a dimensionally meaningless m^4 matrix that still solves "
      "and still looks plausible. To condense an INTENSIVE matrix, scale its "
      "rows by the face areas first. The virtual bucket columns are DROPPED "
      "(they have no column label); use the row/column overload to map a "
      "bucket to a real node.");

  m.def(
      "aggregate_matrix",
      [](const rad::SparseMatrix& face_matrix,
         const Eigen::VectorXi& row_node_numbers,
         const Eigen::VectorXi& col_node_numbers) {
        return rad::aggregate_matrix(
            face_matrix,
            std::span<const NodeNum>(row_node_numbers.data(),
                                     static_cast<std::size_t>(
                                         row_node_numbers.size())),
            std::span<const NodeNum>(col_node_numbers.data(),
                                     static_cast<std::size_t>(
                                         col_node_numbers.size())));
      },
      "face_matrix"_a, "row_node_numbers"_a, "col_node_numbers"_a,
      "Rows and columns labeled independently: `col_node_numbers` has one "
      "entry per matrix COLUMN including the virtual buckets, so the space "
      "bucket can be assigned the space node (or NO_NODE to drop it). With two "
      "label sets there is no triangle to canonicalise into and no diagonal "
      "that means self-coupling, so every mapped entry is summed where it "
      "lands and nothing is discarded.");

  m.def(
      "aggregate_flux",
      [](const Eigen::VectorXd& face_flux_w_m2,
         const Eigen::VectorXi& node_numbers, const Eigen::VectorXd& face_areas) {
        return rad::aggregate_flux(
            face_flux_w_m2,
            std::span<const NodeNum>(node_numbers.data(),
                                     static_cast<std::size_t>(
                                         node_numbers.size())),
            std::span<const double>(face_areas.data(),
                                    static_cast<std::size_t>(
                                        face_areas.size())));
      },
      "face_flux_w_m2"_a, "node_numbers"_a, "face_areas"_a,
      "Face->node flux reduction: W per node from W/m^2 per face.");

  register_optical_tables(m);
  register_sphere_fold(m);
  register_retracer(m);
}

}  // namespace pycanha::bindings::radiative
