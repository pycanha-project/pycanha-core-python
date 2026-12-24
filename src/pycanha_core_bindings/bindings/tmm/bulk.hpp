#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "bindings/tmm/arrays.hpp"
#include "bindings/tmm/submodels.hpp"
#include "bindings/utils/logger.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/node.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

// Internal node indices are 32-bit in the core. nanobind converts an array of
// another integer dtype to the parameter's dtype, and numpy wraps a value that
// does not fit, so an index above 2^31 would silently become another one. The
// int64 overloads of the index calls are registered first (nanobind tries exact
// dtypes before conversions, so int64 and every other dtype except int32 lands
// there) and narrow here: nothing when an index does not fit, and the whole
// call is then rejected and reported. Node numbers need none of this: they are
// 64-bit, and every other integer dtype converts to them exactly.
[[nodiscard]] inline std::optional<std::vector<std::int32_t>>
narrow_indices(std::span<const std::int64_t> indices, BulkReport &report) {
  std::vector<std::int32_t> narrowed;
  narrowed.reserve(indices.size());
  for (const std::int64_t index : indices) {
    if (!std::in_range<std::int32_t>(index)) {
      report.rejected = indices.size();
      report.first_rejections.push_back("index " + std::to_string(index) +
                                        " is outside the int32 range: batch rejected");
      return std::nullopt;
    }
    narrowed.push_back(static_cast<std::int32_t>(index));
  }
  return narrowed;
}

inline void register_bulk_types(nb::module_ &m) {
  nb::class_<BulkReport>(m, "BulkReport",
                         "Outcome of one bulk call on the nodes or the couplings.\n\n"
                         "A bulk call never fails half-way: every entry is either "
                         "taken into the model or rejected, and rejected entries "
                         "leave the model untouched.")
      .def_ro("accepted", &BulkReport::accepted, "Entries written into the model.")
      .def_ro("merged", &BulkReport::merged,
              "Couplings only: accepted entries that met an existing coupling, "
              "or an earlier entry of the same call, resolved by the merge mode.")
      .def_ro("kept", &BulkReport::kept,
              "Accepted entries that left the value as it was, because its maker "
              "ranks above the source of the call (user over file over "
              "generated). Their values are dropped.")
      .def_ro("rejected", &BulkReport::rejected,
              "Entries dropped: unknown or duplicated node, bad value, ...")
      .def_ro("first_rejections", &BulkReport::first_rejections,
              "The first few rejections, described.")
      .def("__repr__", [](const BulkReport &report) {
        return "<BulkReport accepted=" + std::to_string(report.accepted) +
               " merged=" + std::to_string(report.merged) +
               " kept=" + std::to_string(report.kept) +
               " rejected=" + std::to_string(report.rejected) + ">";
      });

  nb::enum_<CouplingMerge>(m, "CouplingMerge",
                           "What a bulk coupling insertion does with a coupling that "
                           "already exists, or that the call gives more than once.")
      .value("OVERWRITE", CouplingMerge::OVERWRITE,
             "The later value replaces the earlier one (as add_coupling).")
      .value("SUM", CouplingMerge::SUM, "The values are added, in call order.")
      .value("NEW", CouplingMerge::NEW, "The first value is kept, later ones are dropped.");

  nb::enum_<NodeAttribute>(m, "NodeAttribute",
                           "Node attribute selector for the bulk getters and setters.")
      .value("T", NodeAttribute::T, "Temperature [K].")
      .value("C", NodeAttribute::C, "Thermal capacity [J/K].")
      .value("QS", NodeAttribute::QS, "Solar heat load [W].")
      .value("QA", NodeAttribute::QA, "Albedo heat load [W].")
      .value("QE", NodeAttribute::QE, "Earth IR heat load [W].")
      .value("QI", NodeAttribute::QI, "Internal heat load [W].")
      .value("QR", NodeAttribute::QR, "Other heat load [W].")
      .value("A", NodeAttribute::A, "Area [m^2].")
      .value("FX", NodeAttribute::FX, "X coordinate [m].")
      .value("FY", NodeAttribute::FY, "Y coordinate [m].")
      .value("FZ", NodeAttribute::FZ, "Z coordinate [m].")
      .value("EPS", NodeAttribute::EPS, "IR emissivity.")
      .value("APH", NodeAttribute::APH, "Solar absorptivity.");
}

constexpr const char *add_nodes_doc =
    "Add a batch of nodes of one type from arrays.\n\n"
    "Every attribute array given must have the length of `numbers`; one left "
    "as None takes its default (zero). A batch sorted by increasing number, "
    "all above the numbers already stored in its block, is appended: O(k). "
    "Any other batch is sorted and merged in. Rejected, and reported: every "
    "copy of a number repeated in the batch, a number that is already a node, "
    "a number outside -(2**47 - 1) .. 2**47 - 1, and the whole batch when an "
    "attribute array has the wrong length. Pointers handed out for formula "
    "binding are invalidated.\n\n"
    "`submodel` is one submodel id for the batch (0, ROOT, by default) or an "
    "array with one per node; an entry for a submodel that does not exist is "
    "rejected. `source` says who makes the nodes: they and the values given "
    "take it as their maker (see owners() and source()).";

// add_nodes(numbers, type, T, C, qs, ...) of the nodes, the network and the
// model.
template <typename Class> void bind_add_nodes(nb::class_<Class> &cls) {
  cls.def(
      "add_nodes",
      [](Class &self, const InArray<NodeNum> &numbers, NodeType type,
                const OptionalDoubleArray &T, const OptionalDoubleArray &C,
                const OptionalDoubleArray &qs, const OptionalDoubleArray &qa,
                const OptionalDoubleArray &qe, const OptionalDoubleArray &qi,
                const OptionalDoubleArray &qr, const OptionalDoubleArray &a,
                const OptionalDoubleArray &fx, const OptionalDoubleArray &fy,
                const OptionalDoubleArray &fz, const OptionalDoubleArray &eps,
                const OptionalDoubleArray &aph, const SubmodelArg &submodel, Origin source) {
        const NodeBatch batch{.type = static_cast<char>(type),
                              .numbers = span_of(numbers),
                              .temperature = span_of(T),
                              .capacity = span_of(C),
                              .qs = span_of(qs),
                              .qa = span_of(qa),
                              .qe = span_of(qe),
                              .qi = span_of(qi),
                              .qr = span_of(qr),
                              .a = span_of(a),
                              .fx = span_of(fx),
                              .fy = span_of(fy),
                              .fz = span_of(fz),
                              .eps = span_of(eps),
                              .aph = span_of(aph),
                              .source = source};
        return with_submodels(submodel, [&](const auto &...ids) { return self.add_nodes(batch, ids...); });
      },
      "numbers"_a, "type"_a = NodeType::DIFFUSIVE_NODE, "T"_a = nb::none(), "C"_a = nb::none(),
      "qs"_a = nb::none(), "qa"_a = nb::none(), "qe"_a = nb::none(), "qi"_a = nb::none(),
      "qr"_a = nb::none(), "a"_a = nb::none(), "fx"_a = nb::none(), "fy"_a = nb::none(),
      "fz"_a = nb::none(), "eps"_a = nb::none(), "aph"_a = nb::none(), nb::kw_only(),
      "submodel"_a = 0, "source"_a = Origin::user, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_nodes_doc);
}

constexpr const char *add_couplings_doc =
    "Add many couplings from arrays of node numbers and values.\n\n"
    "Entry i couples node_1[i] and node_2[i] (either order) with values[i]. "
    "The arrays are read in place and every value is written once, straight "
    "into the coupling storage. Fastest when the entries are sorted by "
    "(smaller node, larger node) -- for an all-diffusive model -- and come "
    "after every coupling already stored: they are then appended. Otherwise "
    "they are sorted and merged in place. A coupling that already exists, or "
    "that the call gives twice, is resolved by `merge` (OVERWRITE by default, "
    "as add_coupling). Dropped, and reported: an unknown node, the same node "
    "on both ends, a negative or non-finite value.\n\n"
    "`source` says who writes, the user by default. It may write new couplings "
    "and those whose maker does not rank higher (user over file over "
    "generated), and becomes their maker; the others keep their value and are "
    "counted in BulkReport.kept. Write couplings computed from a radiative "
    "trace with Origin.RADIATIVE. Outside a solve, a value also removes a "
    "formula of a lower rank on its coupling.";

constexpr const char *add_couplings_sm_doc =
    "The same for nodes of submodels. `submodel_1` and `submodel_2` are the "
    "submodels of node_1 and node_2 (0 for ROOT): one id for all of them, or "
    "an array with one per coupling. Both must be given.";

constexpr const char *append_couplings_doc =
    "Append couplings given by INTERNAL node index (offset + idx), with no "
    "node-number lookup, no sorting and no merging: the fastest path, for "
    "callers that already know the internal order. Within each block "
    "(diffusive-diffusive, diffusive-boundary, boundary-boundary) the "
    "entries must be strictly increasing in (lower index, higher index) "
    "and come after every coupling already stored; the order is checked "
    "and a call that breaks it, or holds an index outside the int32 range, "
    "is rejected whole. The couplings take `source` as their maker.";

constexpr const char *coupling_get_values_doc =
    "Values of many couplings; a missing coupling or node reads as NaN.";

constexpr const char *coupling_set_values_doc =
    "Change the values of existing couplings; a missing coupling or node, "
    "or a negative value, is skipped and reported. `source` as in "
    "add_couplings.";

// append_couplings of the coupling containers and of CouplingMatrices.
template <typename Class> void bind_append_couplings(nb::class_<Class> &cls) {
  cls.def(
          "append_couplings",
          [](Class &self, const InArray<std::int64_t> &idx_1, const InArray<std::int64_t> &idx_2,
             const DoubleArray &values, std::int32_t offset, Origin source) {
            BulkReport out_of_range;
            const auto narrowed_1 = narrow_indices(span_of(idx_1), out_of_range);
            if (!narrowed_1.has_value()) {
              return out_of_range;
            }
            const auto narrowed_2 = narrow_indices(span_of(idx_2), out_of_range);
            if (!narrowed_2.has_value()) {
              return out_of_range;
            }
            const std::vector<CouplingChunk> chunks{CouplingChunk{.idx_1 = *narrowed_1,
                                                                  .idx_2 = *narrowed_2,
                                                                  .values = span_of(values),
                                                                  .offset = offset}};
            return self.append_couplings(chunks, source);
          },
          "idx_1"_a, "idx_2"_a, "values"_a, "offset"_a = 0, nb::kw_only(),
          "source"_a = Origin::user, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), append_couplings_doc)
      .def(
          "append_couplings",
          [](Class &self, const InArray<std::int32_t> &idx_1, const InArray<std::int32_t> &idx_2,
             const DoubleArray &values, std::int32_t offset, Origin source) {
            const std::vector<CouplingChunk> chunks{CouplingChunk{.idx_1 = span_of(idx_1),
                                                                  .idx_2 = span_of(idx_2),
                                                                  .values = span_of(values),
                                                                  .offset = offset}};
            return self.append_couplings(chunks, source);
          },
          "idx_1"_a, "idx_2"_a, "values"_a, "offset"_a = 0, nb::kw_only(),
          "source"_a = Origin::user, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), append_couplings_doc);
}

// The bulk coupling methods of Couplings, ConductiveCouplings and
// RadiativeCouplings, which share their names. add_couplings reads int64 and
// int32 arrays in place; the int64 overload comes first, so that an array of
// any other dtype converts to int64 and no number wraps.
template <typename Class> void bind_bulk_couplings(nb::class_<Class> &cls) {
  cls.def(
         "add_couplings",
         [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2,
            const DoubleArray &values, CouplingMerge merge, Origin source) {
           return self.add_couplings(span_of(node_1), span_of(node_2), span_of(values), merge,
                                      source);
         },
         "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
         nb::kw_only(), "source"_a = Origin::user,
         nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_couplings",
          [](Class &self, const InArray<std::int32_t> &node_1, const InArray<std::int32_t> &node_2,
             const DoubleArray &values, CouplingMerge merge, Origin source) {
            return self.add_couplings(span_of(node_1), span_of(node_2), span_of(values), merge,
                                      source);
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::kw_only(), "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_couplings",
          [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2,
             const DoubleArray &values, CouplingMerge merge, const SubmodelArg &submodel_1,
             const SubmodelArg &submodel_2, Origin source) {
            return with_submodels(submodel_1, submodel_2, node_1.shape(0),
                                  [&](const auto &ids_1, const auto &ids_2) {
                                    return self.add_couplings(span_of(node_1), span_of(node_2),
                                                              span_of(values), merge, ids_1,
                                                              ids_2, source);
                                  });
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::kw_only(), "submodel_1"_a, "submodel_2"_a, "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_sm_doc)
      .def(
          "add_couplings",
          [](Class &self, const InArray<std::int32_t> &node_1, const InArray<std::int32_t> &node_2,
             const DoubleArray &values, CouplingMerge merge, const SubmodelArg &submodel_1,
             const SubmodelArg &submodel_2, Origin source) {
            return with_submodels(submodel_1, submodel_2, node_1.shape(0),
                                  [&](const auto &ids_1, const auto &ids_2) {
                                    return self.add_couplings(span_of(node_1), span_of(node_2),
                                                              span_of(values), merge, ids_1,
                                                              ids_2, source);
                                  });
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::kw_only(), "submodel_1"_a, "submodel_2"_a, "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_sm_doc);
  bind_append_couplings(cls);
  cls.def(
         "get_values",
          [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2) {
            std::vector<double> values(node_1.shape(0), std::numeric_limits<double>::quiet_NaN());
            static_cast<void>(self.get_values(span_of(node_1), span_of(node_2), values));
            return to_numpy(std::move(values));
          },
          "node_1"_a, "node_2"_a, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
          coupling_get_values_doc)
      .def(
          "get_values",
          [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2,
             const SubmodelArg &submodel_1, const SubmodelArg &submodel_2) {
            std::vector<double> values(node_1.shape(0), std::numeric_limits<double>::quiet_NaN());
            static_cast<void>(with_submodels(
                submodel_1, submodel_2, values.size(), [&](const auto &ids_1, const auto &ids_2) {
                  return self.get_values(span_of(node_1), span_of(node_2),
                                         std::span<double>(values), ids_1, ids_2);
                }));
            return to_numpy(std::move(values));
          },
          "node_1"_a, "node_2"_a, nb::kw_only(), "submodel_1"_a, "submodel_2"_a,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
          "The same for nodes of submodels, given as in add_couplings.")
      .def(
          "set_values",
          [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2,
             const DoubleArray &values, Origin source) {
            return self.set_values(span_of(node_1), span_of(node_2), span_of(values), source);
          },
          "node_1"_a, "node_2"_a, "values"_a, nb::kw_only(), "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), coupling_set_values_doc)
      .def(
          "set_values",
          [](Class &self, const InArray<NodeNum> &node_1, const InArray<NodeNum> &node_2,
             const DoubleArray &values, const SubmodelArg &submodel_1,
             const SubmodelArg &submodel_2, Origin source) {
            return with_submodels(submodel_1, submodel_2, node_1.shape(0),
                                  [&](const auto &ids_1, const auto &ids_2) {
                                    return self.set_values(span_of(node_1), span_of(node_2),
                                                           span_of(values), ids_1, ids_2,
                                                           source);
                                  });
          },
          "node_1"_a, "node_2"_a, "values"_a, nb::kw_only(), "submodel_1"_a, "submodel_2"_a,
          "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
          "The same for nodes of submodels, given as in add_couplings.")
      .def(
          "to_arrays",
          [](Class &self) {
            auto arrays = self.to_arrays();
            return std::make_tuple(to_numpy(std::move(arrays.node_1)),
                                   to_numpy(std::move(arrays.node_2)),
                                   to_numpy(std::move(arrays.values)));
          },
          nb::rv_policy::move,
          "Every stored coupling as (node_1, node_2, values) arrays, in internal "
          "order. Raises RuntimeError when a node belongs to a submodel: use "
          "to_arrays_sm().")
      .def(
          "to_arrays_sm",
          [](Class &self) {
            auto arrays = self.to_arrays_sm();
            return std::make_tuple(to_numpy(std::move(arrays.node_1)),
                                   to_numpy(std::move(arrays.node_2)),
                                   to_numpy(std::move(arrays.values)),
                                   ids_to_numpy(arrays.submodel_1),
                                   ids_to_numpy(arrays.submodel_2));
          },
          nb::rv_policy::move,
          "Every stored coupling as (node_1, node_2, values, submodel_1, "
          "submodel_2) arrays, in the order of to_arrays(). The submodels are "
          "uint16.");
}

constexpr const char *set_types_doc =
    "Change the type of many nodes at once (DIFFUSIVE or BOUNDARY), from a "
    "list or an array of node numbers.\n\n"
    "Each node keeps its attributes and couplings; the nodes and the coupling "
    "matrices are reordered once for all of them. Unknown node numbers are "
    "rejected and reported; a node that already has the type is accepted "
    "unchanged. A solver initialised before the call must be initialised "
    "again. `submodel` is one submodel id, or an array with one per node.";

constexpr const char *node_set_values_doc =
    "Set one attribute of many nodes. Unknown nodes are skipped and reported; "
    "for a node given twice the last value wins. `submodel` is one submodel id, "
    "or an array with one per node.\n\n"
    "`source` says who writes, the user by default. A value whose maker ranks "
    "higher (user over file over generated) stays and is counted in "
    "BulkReport.kept; inside a solve every temperature is taken. Outside a "
    "solve the values take `source` as their maker (see source()), and a "
    "formula of a lower rank on them is removed.";

constexpr const char *node_get_values_doc =
    "One attribute of the given nodes (NaN for an unknown one), or of every "
    "node in internal order when node_nums is None. `submodel` is one submodel "
    "id, or an array with one per node.";

// The bulk node getters and setters of Nodes.
template <typename Class> void bind_bulk_node_values(nb::class_<Class> &cls) {
  cls.def("reserve", &Class::reserve, "num_nodes"_a,
          "Reserve storage for num_nodes nodes in total.")
      .def_prop_ro("structure_version", &Class::structure_version,
                   "Changes whenever a node is added, removed or moved.")
      .def(
          "node_numbers", [](const Class &self) { return to_numpy(self.node_numbers()); },
          "User numbers of every node, in internal order. Raises RuntimeError "
          "when a node belongs to a submodel, because the numbers alone do not "
          "tell those nodes apart: use node_numbers_sm().")
      .def(
          "node_numbers_sm",
          [](const Class &self) {
            auto [numbers, submodels] = self.node_numbers_sm();
            return std::make_pair(to_numpy(std::move(numbers)), ids_to_numpy(submodels));
          },
          nb::rv_policy::move,
          "Numbers (int64) and submodel ids (uint16) of every node, in internal "
          "order.")
      .def(
          "node_keys", [](const Class &self) { return to_numpy(self.node_keys()); },
          "Node keys of every node, in internal order (see node_key_make). The "
          "key of a ROOT node is its number.")
      .def(
          "set_values",
          [](Class &self, NodeAttribute attribute, const InArray<NodeNum> &node_nums,
             const DoubleArray &values, const SubmodelArg &submodel, Origin source) {
            return with_submodels(submodel, [&](const auto &...ids) {
              return self.set_values(attribute, span_of(node_nums), span_of(values), ids...,
                                     source);
            });
          },
          "attribute"_a, "node_nums"_a, "values"_a, nb::kw_only(), "submodel"_a = 0,
          "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), node_set_values_doc)
      .def(
          "set_types",
          [](Class &self, const InArray<NodeNum> &node_nums, NodeType node_type,
             const SubmodelArg &submodel) {
            return with_submodels(submodel, [&](const auto &...ids) {
              return self.set_types(span_of(node_nums), static_cast<char>(node_type), ids...);
            });
          },
          "node_nums"_a, "node_type"_a, nb::kw_only(), "submodel"_a = 0,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), set_types_doc)
      .def(
          "set_types",
          [](Class &self, const std::vector<NodeNum> &node_nums, NodeType node_type,
             const SubmodelArg &submodel) {
            return with_submodels(submodel, [&](const auto &...ids) {
              return self.set_types(node_nums, static_cast<char>(node_type), ids...);
            });
          },
          "node_nums"_a, "node_type"_a, nb::kw_only(), "submodel"_a = 0,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), set_types_doc)
      .def(
          "get_values",
          [](const Class &self, NodeAttribute attribute,
             const std::optional<InArray<NodeNum>> &node_nums, const SubmodelArg &submodel) {
            if (!node_nums.has_value()) {
              const auto *id = std::get_if<SubmodelId>(&submodel);
              if ((id == nullptr) || (*id != pycanha::ROOT_SUBMODEL)) {
                throw std::invalid_argument("get_values: a submodel needs node_nums; without "
                                            "them the values of every node are returned");
              }
              return to_numpy(self.get_values(attribute));
            }
            std::vector<double> values(node_nums->shape(0),
                                       std::numeric_limits<double>::quiet_NaN());
            static_cast<void>(with_submodels(submodel, [&](const auto &...ids) {
              return self.get_values(attribute, span_of(*node_nums), std::span<double>(values),
                                     ids...);
            }));
            return to_numpy(std::move(values));
          },
          "attribute"_a, "node_nums"_a = nb::none(), nb::kw_only(), "submodel"_a = 0,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), node_get_values_doc);
}

} // namespace pycanha::bindings::tmm
