#pragma once
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "bindings/utils/logger.hpp"
#include "bindings/utils/ownership.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/radiative/radiative.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace pycanha::bindings::radiative {

namespace nb = nanobind;
using namespace nanobind::literals;  // NOLINT(build/namespaces)

namespace rad = pycanha::radiative;
namespace gmm = pycanha::gmm;

using NodeNumVector = Eigen::Matrix<NodeNum, Eigen::Dynamic, 1>;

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
// The pointer to its model that a retracer keeps. A ThermalModel owns the solvers
// that own a retracer set on one of them, so a pointer that holds the Python
// object of the model, and with it the ThermalModel, would keep all of them for
// ever. The pointer the solvers themselves use does not.
inline std::shared_ptr<pycanha::ThermalMathematicalModel> model_of_retracer(
    nb::handle_t<pycanha::ThermalMathematicalModel> tmm) {
  using pycanha::ThermalMathematicalModel;
  const auto* model = nb::inst_ptr<ThermalMathematicalModel>(tmm);
  if (PyObject* owner = pycanha::bindings::utils::thermal_models().find(model)) {
    return nb::inst_ptr<pycanha::ThermalModel>(owner)->solvers().tmm_ptr();
  }
  return nb::cast<std::shared_ptr<ThermalMathematicalModel>>(tmm);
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

  // ---- enums --------------------------------------------------------------
  nb::enum_<rad::PartKind>(m, "PartKind",
                           "Role of a part inside the raytraced scene.")
      .value("Spacecraft", rad::PartKind::Spacecraft)
      .value("Articulated", rad::PartKind::Articulated)
      .value("CelestialBody", rad::PartKind::CelestialBody);

  nb::enum_<rad::Band>(m, "Band", "Named radiation band (data-model dimension).")
      .value("IR", rad::Band::IR)
      .value("Solar", rad::Band::Solar);

  nb::enum_<rad::AccumLayout>(
      m, "AccumLayout",
      "Accumulator buffer layout. Both layouts yield bit-identical results for "
      "the same seed (cells accumulate as integers).")
      .value("Dense", rad::AccumLayout::Dense,
             "One Nf x Nf buffer, the fast path of small models. A device that "
             "cannot hold it in one buffer works in blocks, as Tiled, with the "
             "same result.")
      .value("Tiled", rad::AccumLayout::Tiled,
             "Blocks of tile_rows x Nf, made sparse on the CPU one by one: for "
             "large models.");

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
             Eigen::Matrix<bool, Eigen::Dynamic, 1> face_active,
             std::vector<std::string> emissivity_ir_tables) {
            new (self) rad::MaterialTable{.properties = std::move(properties),
                                          .emissivity_ir_tables = std::move(emissivity_ir_tables),
                                          .face_material = std::move(face_material),
                                          .face_active = std::move(face_active)};
          },
          "properties"_a, "face_material"_a, "face_active"_a,
          "emissivity_ir_tables"_a = std::vector<std::string>{},
          "Build from the (M, 6) material properties, the (Nf,) per-face "
          "material index (-1 = none), the (Nf,) per-face activity mask and "
          "the names of the emissivity tables (none, or one per material).")
      .def_rw("properties", &rad::MaterialTable::properties,
              "(M, 6) rows [eps_ir, spec_ir, tau_ir, alpha_sol, spec_sol, "
              "tau_sol].")
      .def_rw("emissivity_ir_tables", &rad::MaterialTable::emissivity_ir_tables,
              "Per row of `properties`, the name of the table that gives the IR "
              "emissivity against temperature, or empty: an empty list, or one "
              "entry per row. A trace reads the numbers in `properties`; only "
              "RadiativeRetracer reads the tables. Reading returns a copy: "
              "assign a whole list.")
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
             std::uint32_t max_bounces, bool normal_emission) {
            // By field name: seed and max_bounces are both uint32_t, so a
            // reorder of the core struct must fail to compile, not swap them.
            new (self) rad::TraceSettings{.rays_per_face = rays_per_face,
                                          .seed = seed,
                                          .energy_threshold = energy_threshold,
                                          .max_bounces = max_bounces,
                                          .normal_emission = normal_emission};
          },
          // The keyword defaults are the core's, so TraceSettings(seed=1)
          // and TraceSettings() differ only in the seed.
          "rays_per_face"_a = trace_defaults.rays_per_face,
          "seed"_a = trace_defaults.seed,
          "energy_threshold"_a = trace_defaults.energy_threshold,
          "max_bounces"_a = trace_defaults.max_bounces,
          "normal_emission"_a = trace_defaults.normal_emission,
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
              "hemisphere (the legacy `_Nodes` mode; vf/exchange only).");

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
             double exponent, bool keep_full_matrix) {
            new (self)
                rad::TriangulationConfig{mode, exponent, keep_full_matrix};
          },
          "mode"_a = rad::TriangulationMode::RayDensity, "exponent"_a = 0.4,
          "keep_full_matrix"_a = false, "Build a triangulation configuration.")
      .def_rw("mode", &rad::TriangulationConfig::mode,
              "Which combination rule to apply.")
      .def_rw("exponent", &rad::TriangulationConfig::exponent,
              "RayDensity only; must be > 0. 1.0 reduces the weight to "
              "inverse-variance weighting.")
      .def_rw("keep_full_matrix", &rad::TriangulationConfig::keep_full_matrix,
              "Also keep the raw, untriangulated matrix (both triangles) "
              "alongside the combined upper triangle. Doubles the result "
              "memory; for debugging a model, not for production runs.");

  nb::class_<rad::AccumConfig>(
      m, "AccumConfig",
      "Accumulator configuration: layout, tile height, readback sparsity "
      "threshold and triangulation rule.")
      .def(nb::init<>(), "Create the default (Dense) configuration.")
      .def(
          "__init__",
          [](rad::AccumConfig* self, rad::AccumLayout layout,
             std::uint32_t tile_rows, double sparse_threshold,
             rad::TriangulationConfig triangulation) {
            new (self) rad::AccumConfig{layout, tile_rows, sparse_threshold,
                                        triangulation};
          },
          "layout"_a = rad::AccumLayout::Dense, "tile_rows"_a = 0,
          "sparse_threshold"_a = 0.0,
          "triangulation"_a = rad::TriangulationConfig{},
          "Build an accumulator configuration.")
      .def_rw("layout", &rad::AccumConfig::layout, "Dense or Tiled.")
      .def_rw("tile_rows", &rad::AccumConfig::tile_rows,
              "Tiled only; row-block height (0 is invalid, must be set). A "
              "device that cannot hold blocks of this height uses smaller "
              "ones.")
      .def_rw("sparse_threshold", &rad::AccumConfig::sparse_threshold,
              "Drop result entries with abs(value) <= threshold (0 keeps any "
              "nonzero). The comparison is on the INTENSIVE value and happens "
              "AFTER the two directions are combined, so a pair is dropped "
              "only when both directions are negligible. Row sums and "
              "statistics are computed BEFORE thresholding, so "
              "closure/conservation accounting stays exact.")
      .def_rw("triangulation", &rad::AccumConfig::triangulation,
              "Applies to the VF and the exchange accumulator alike.");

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
          "GPU trace time in nanoseconds.");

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
          "stats",
          [](const rad::ExchangeResult& r) -> const rad::TraceStats& {
            return r.stats;
          },
          nb::rv_policy::reference_internal, "TraceStats for this result.");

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
              "One readback block for the configured layout.");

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
             rad::Band band, rad::AccumConfig config) {
            new (self) rad::ExchangeAccumulator(scene, band, config);
          },
          "scene"_a, "band"_a, "config"_a = rad::AccumConfig{},
          nb::keep_alive<1, 2>(),
          "Allocate an accumulator for `scene` in `band` (Dense by default).")
      .def("reset", &rad::ExchangeAccumulator::reset,
           "Clear all accumulated energy.")
      .def("result", &rad::ExchangeAccumulator::result,
           "Read back + normalize into an ExchangeResult (callable "
           "repeatedly).")
      .def("conservation_error", &rad::ExchangeAccumulator::conservation_error,
           "Max over rows of abs(full row sum - rays * scale) in raw "
           "fixed-point units. Zero by construction, so a nonzero value means "
           "a broken kernel, not Monte-Carlo noise.");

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
        "config"_a = rad::AccumConfig{},
        "Byte requirements of `config` on `scene`, so a run can fail fast "
        "with a clear message instead of exhausting device memory mid-trace.");

  // ---- retracer -----------------------------------------------------------
  nb::enum_<rad::PatternState>(
      m, "PatternState",
      "Optical states RadiativeRetracer.initialize() traces to find which node "
      "pairs need a radiative coupling: each material whose IR emissivity is a "
      "table takes, in every face,")
      .value("LOW", rad::PatternState::LOW,
             "its lowest emissivity (the smallest value of the table).")
      .value("MID", rad::PatternState::MID,
             "the mean of its lowest and highest emissivity.")
      .value("HIGH", rad::PatternState::HIGH, "its highest emissivity.");

  // nanobind converts each default when the function is defined, so a local is
  // enough; the values are the core's.
  const rad::RetracerOptions retracer_defaults{};
  nb::class_<rad::RetracerOptions>(m, "RetracerOptions",
                                   "Knobs of a RadiativeRetracer, fixed when it "
                                   "is made.")
      .def(
          "__init__",
          [](rad::RetracerOptions* self, const rad::TraceSettings& trace,
             const rad::AccumConfig& accum, std::set<rad::PatternState> pattern_states,
             rad::RetraceThreshold retrace_dT, bool write_back,
             pycanha::ExistingCouplingOptions existing) {
            new (self) rad::RetracerOptions{.trace = trace,
                                            .accum = accum,
                                            .pattern_states = std::move(pattern_states),
                                            .retrace_dT = std::move(retrace_dT),
                                            .write_back = write_back,
                                            .existing = existing};
          },
          "trace"_a = retracer_defaults.trace, "accum"_a = retracer_defaults.accum,
          "pattern_states"_a = retracer_defaults.pattern_states,
          "retrace_dT"_a = retracer_defaults.retrace_dT,
          "write_back"_a = retracer_defaults.write_back,
          "existing"_a = retracer_defaults.existing, "Create the options.")
      .def_rw("trace", &rad::RetracerOptions::trace,
              "Rays per face, seed and the other settings of every trace. The "
              "seed is fixed, so two runs of one model give the same couplings.")
      .def_rw("accum", &rad::RetracerOptions::accum,
              "Accumulator layout and sparse threshold, as for any exchange "
              "trace.")
      .def_rw("pattern_states", &rad::RetracerOptions::pattern_states,
              "Optical states traced by initialize() to find the pattern. "
              "Reading returns a copy: assign a whole set.")
      .def_rw("retrace_dT", &rad::RetracerOptions::retrace_dT,
              "Temperature change [K] that makes it trace again: one value for "
              "every node with an active face, or a dict {node number: value}, "
              "checked on the listed nodes only. Not negative; 0 traces again "
              "on any change.")
      .def_rw("write_back", &rad::RetracerOptions::write_back,
              "Insert the couplings that are not stored in the model into it "
              "after a solve. The retracer and the solver then need "
              "initialize() again.")
      .def_rw("existing", &rad::RetracerOptions::existing,
              "What initialize() does with the radiative couplings that the "
              "user or a file gave between nodes that the traces couple. During "
              "a solve they always stay.");

  nb::class_<rad::RetracerStatistics>(
      m, "RetracerStatistics",
      "What a RadiativeRetracer has done since its last initialize().")
      .def_ro("initialize_traces", &rad::RetracerStatistics::initialize_traces,
              "Traces made by initialize(): one per pattern state, plus the one "
              "at the current temperatures.")
      .def_ro("traces", &rad::RetracerStatistics::traces,
              "Every trace since initialize(), its own included.")
      .def_ro("pattern_couplings", &rad::RetracerStatistics::pattern_couplings,
              "Radiative couplings in the model after initialize().")
      .def_ro("existing", &rad::RetracerStatistics::existing,
              "What initialize() did with the couplings of the user or a file.")
      .def_ro("faces_without_node", &rad::RetracerStatistics::faces_without_node,
              "Active faces without a node, whose optical properties are taken "
              "at 273.15 K and whose couplings are dropped.")
      .def_ro("overflow_couplings", &rad::RetracerStatistics::overflow_couplings,
              "Of the last trace: couplings that are not stored in the model.")
      .def_ro("overflow_share", &rad::RetracerStatistics::overflow_share,
              "Of the last trace: their share of the sum of every coupling "
              "[m^2/m^2].")
      .def_ro("space_total", &rad::RetracerStatistics::space_total,
              "Of the last trace, over the faces with a node: the couplings to "
              "space [m^2].")
      .def_ro("inactive_total", &rad::RetracerStatistics::inactive_total,
              "The same for what inactive faces absorb [m^2], dropped from the "
              "couplings.")
      .def_ro("lost_total", &rad::RetracerStatistics::lost_total,
              "The same for the Monte-Carlo residue [m^2], dropped from the "
              "couplings.")
      .def_ro("intra_node_total", &rad::RetracerStatistics::intra_node_total,
              "The same for the couplings between two faces of one node [m^2].")
      .def_ro("last_trace_time", &rad::RetracerStatistics::last_trace_time,
              "Wall time of the last retrace [s]: properties, trace, read back, "
              "reduction to nodes and write into the model.")
      .def_ro("trace_time", &rad::RetracerStatistics::trace_time,
              "Wall time of every retrace since initialize() [s], its own traces "
              "not included.")
      .def_ro("last_trace", &rad::RetracerStatistics::last_trace,
              "The TraceStats of the last trace.");

  nb::class_<rad::RadiativeRetracer, pycanha::solvers::Retracer>(
      m, "RadiativeRetracer",
      "IR radiative couplings that follow temperature-dependent "
      "emissivities.\n\n"
      "A face takes the optical properties of its material, with the IR "
      "emissivity read from the material's table (see "
      "OpticalMaterial.emissivity_ir_table) at the temperature of the face's "
      "node. initialize() finds the pattern and writes the couplings; attached "
      "to a solver (Solver.set_retracer) it traces again during the solve when "
      "a node moved more than RetracerOptions.retrace_dT, and lets the solver "
      "converge only on couplings traced at its temperatures. Call "
      "initialize() before the solver's, and again when is_initialized() is "
      "False.\n\n"
      "It writes every radiative coupling of the model that neither the user "
      "nor a file set. Theirs keep their value, unless "
      "RetracerOptions.existing says otherwise. A formula or a callback runs "
      "after the retracer and can write any of them. A coupling computed by "
      "hand from a trace is the user's unless it is written with "
      "source=Origin.RADIATIVE.\n\n"
      "Only the IR band is traced: solar loads are not touched.",
      nb::is_final())
      .def(
          "__init__",
          [](rad::RadiativeRetracer* self, rad::Device& device,
             const std::shared_ptr<gmm::GeometryModel>& geometry,
             nb::handle_t<pycanha::ThermalMathematicalModel> tmm, NodeNum space_node,
             rad::RetracerOptions options) {
            new (self) rad::RadiativeRetracer(device, geometry, model_of_retracer(tmm),
                                              space_node, std::move(options));
          },
          "device"_a, "gmm"_a, "tmm"_a, "space_node"_a,
          "options"_a = retracer_defaults, nb::keep_alive<1, 2>(),
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
          "Read the geometry and build its scene on `device`.\n\n"
          "The geometry is read here only. Later changes to it are not seen, "
          "and nothing reports them: after a change of shape, position or "
          "optical properties, make a new retracer. Raises ValueError for a "
          "negative threshold or a geometry that is empty or that the scene "
          "refuses.")
      .def("initialize", &rad::RadiativeRetracer::initialize,
           nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Trace at the pattern states and at the current temperatures, "
           "insert the node pairs they couple into the model and write the "
           "couplings.\n\n"
           "Raises ValueError when the space node or a node of an active face "
           "is not in the model, a table is missing or extrapolates linearly, "
           "an emissivity leaves [0, 1] or the IR properties of a material add "
           "up to more than 1 at a point of its table, or a threshold names a "
           "node that is not in the model.")
      .def("is_initialized", &rad::RadiativeRetracer::is_initialized,
           "Whether a solve can start without another initialize().\n\n"
           "False before initialize(), after a solve that wrote couplings back, "
           "and from the moment the model's nodes or stored radiative couplings "
           "change, a parameter or a table is added, removed or resized, or the "
           "values of an emissivity table the geometry uses change. New "
           "temperatures and coupling values, formulas and conductive couplings "
           "never make it False, nor does a change of the geometry, which is "
           "not seen.")
      .def_prop_ro("space_node", &rad::RadiativeRetracer::space_node,
                   "Number of the node that stands for space.")
      .def(
          "options",
          [](const rad::RadiativeRetracer& self) { return self.options(); },
          "A copy of the options it was made with.")
      .def(
          "statistics",
          [](const rad::RadiativeRetracer& self) { return self.statistics(); },
          "A copy of what it has done since its last initialize().");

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
      "gebhart_node_factors",
      [](const rad::SparseMatrix& vf, const Eigen::VectorXd& emissivity,
         const NodeNumVector& node_numbers, const Eigen::VectorXd& face_areas,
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
      [](const NodeNumVector& node_numbers) {
        const std::vector<NodeNum> nodes = rad::aggregate_nodes(
            std::span<const NodeNum>(node_numbers.data(),
                                     static_cast<std::size_t>(
                                         node_numbers.size())));
        return NodeNumVector(
            Eigen::Map<const NodeNumVector>(nodes.data(),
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

  m.def(
      "aggregate_matrix",
      [](const rad::SparseMatrix& face_matrix,
         const NodeNumVector& node_numbers) {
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
         const NodeNumVector& row_node_numbers,
         const NodeNumVector& col_node_numbers) {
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
         const NodeNumVector& node_numbers, const Eigen::VectorXd& face_areas) {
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
}

}  // namespace pycanha::bindings::radiative
