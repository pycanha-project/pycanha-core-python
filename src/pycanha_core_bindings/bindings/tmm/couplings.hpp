#pragma once

#include <cstdint>
#include <memory>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings/tmm/bulk.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

using pycanha::ConductiveCouplings;
using pycanha::Coupling;
using pycanha::CouplingMatrices;
using pycanha::Couplings;
using pycanha::Index;
using pycanha::IntAddress;
using pycanha::Nodes;
using pycanha::RadiativeCouplings;

namespace pycanha::bindings::tmm {

inline void Coupling_b(nb::module_ &m) {
  nb::class_<Coupling>(m, "Coupling",
                      "Thermal coupling (conductance) between two nodes.")
      .def(nb::init<Index, Index, double>(), "node_1"_a, "node_2"_a, "value"_a,
           "Create a coupling between two nodes with a conductance value.")
      .def_prop_rw("node_1", &Coupling::get_node_1, &Coupling::set_node_1,
                   "First node number.")
      .def_prop_rw("node_2", &Coupling::get_node_2, &Coupling::set_node_2,
                   "Second node number.")
      .def_prop_rw("value", &Coupling::get_value, &Coupling::set_value,
                   "Conductance value [W/K] or radiative exchange factor [m^2].");
}

inline void CouplingSources_b(nb::module_ &m) {
  using pycanha::CouplingBlock;
  using pycanha::CouplingSources;
  using pycanha::Origin;

  nb::enum_<CouplingBlock>(m, "CouplingBlock", "The three blocks of a CouplingMatrices.")
      .value("DD", CouplingBlock::dd, "Diffusive-diffusive.")
      .value("DB", CouplingBlock::db, "Diffusive-boundary.")
      .value("BB", CouplingBlock::bb, "Boundary-boundary.");

  nb::class_<CouplingSources>(
      m, "CouplingSources",
      "Who made each stored coupling of one block (see "
      "CouplingMatrices.sources()). Read only.")
      .def(
          "laid_out",
          [](const CouplingSources &self) {
            const auto stored = self.laid_out();
            std::vector<std::uint8_t> origins;
            origins.reserve(stored.size());
            for (const Origin origin : stored) {
              origins.push_back(std::to_underlying(pycanha::detail::origin_in(origin)));
            }
            return to_numpy(std::move(origins));
          },
          "The makers laid out so far, one per stored entry in the order of the "
          "values of the compressed block, as a uint8 array of Origin values "
          "(Origin(value) gives the member). The couplings inserted one at a "
          "time since the last compress() are not among them.")
      .def("pending_count", &CouplingSources::pending_count,
           "Couplings inserted one at a time since the last compress(), whose "
           "maker is not laid out yet.")
      .def("memory_bytes", &CouplingSources::memory_bytes,
           "Bytes held, reserved capacity included.");
}

inline void CouplingMatrices_b(nb::module_ &m) {
  nb::class_<CouplingMatrices> cls(m, "CouplingMatrices",
                               "Sparse coupling matrices (dd, db, bb blocks).\n\n"
                               "Stores conductance values in three sparse matrices:\n"
                               "diffusive-diffusive, diffusive-boundary, and\n"
                               "boundary-boundary. Indexed by internal node indices.");
  cls.def(nb::init<>(), "Create empty coupling matrices.")
      .def_prop_ro("num_diff_nodes",
                   [](CouplingMatrices &self) {
                     return static_cast<Index>(self.sparse_dd().rows());
                   },
                   "Number of diffusive nodes in the matrices.")
      .def_prop_ro("num_bound_nodes",
                   [](CouplingMatrices &self) {
                     return static_cast<Index>(self.sparse_db().cols());
                   },
                   "Number of boundary nodes in the matrices.")
      .def_prop_ro("num_nodes",
                   [](CouplingMatrices &self) {
                     return static_cast<Index>(self.sparse_db().rows() +
                                               self.sparse_db().cols());
                   },
                   "Total number of nodes in the matrices.")
      .def_prop_ro("structure_version", &CouplingMatrices::structure_version,
                   "Changes whenever a coupling is inserted or removed, or the "
                   "stored couplings move for a new node order; a bulk call "
                   "changes it once. A new value for an existing coupling leaves "
                   "it unchanged. Solvers compare it with the value seen by "
                   "initialize(), because their patterns and index tables are "
                   "built from the stored entries.")
      .def("add_ovw_coupling_from_node_idxs",
           &CouplingMatrices::add_ovw_coupling_from_node_idxs, "idx1"_a,
           "idx2"_a, "value"_a,
           "Add or overwrite a coupling value by internal indices, as the user. "
           "Returns whether the value was written.")
      .def("add_ovw_coupling_from_node_idxs_verbose",
           &CouplingMatrices::add_ovw_coupling_from_node_idxs_verbose, "idx1"_a,
           "idx2"_a, "value"_a,
           "The same, with a message when it overwrites.")
      .def("add_sum_coupling_from_node_idxs",
           &CouplingMatrices::add_sum_coupling_from_node_idxs, "idx1"_a,
           "idx2"_a, "value"_a,
           "Add a coupling value, summing with any existing value. Returns "
           "whether the value was written.")
      .def("add_sum_coupling_from_node_idxs_verbose",
           &CouplingMatrices::add_sum_coupling_from_node_idxs_verbose, "idx1"_a,
           "idx2"_a, "value"_a,
           "The same, with a message when it sums.")
      .def("add_new_coupling_from_node_idxs",
           &CouplingMatrices::add_new_coupling_from_node_idxs, "idx1"_a,
           "idx2"_a, "value"_a,
           "Add a coupling only if it does not already exist. Returns whether "
           "the value was written.")
      .def("get_source_from_idx", &CouplingMatrices::get_source_from_idx, "idx1"_a,
           "idx2"_a,
           "Who made the coupling between two internal indices, or None when it "
           "is not stored. It compresses the block first when couplings were "
           "inserted one at a time.")
      .def("get_conductor_value_from_idx",
           &CouplingMatrices::get_conductor_value_from_idx, "idx1"_a, "idx2"_a,
           "Get conductance value by internal indices.")
      .def("set_conductor_value_from_idx",
           &CouplingMatrices::set_conductor_value_from_idx, "idx1"_a, "idx2"_a,
           "value"_a,
           "Set conductance value by internal indices, as the user. Returns "
           "whether the value was written.")
      .def(
          "get_conductor_value_pointer_from_idx",
          [](CouplingMatrices &self, Index idx1, Index idx2) {
            return reinterpret_cast<std::uintptr_t>(
                self.get_conductor_value_ref_from_idx(idx1, idx2));
          },
          "idx1"_a, "idx2"_a,
          "Memory address of the conductance value for formula binding.")
      .def("get_conductor_value_address_from_idx",
           &CouplingMatrices::get_conductor_value_address_from_idx, "idx1"_a,
           "idx2"_a,
           "Memory address (as int) of the conductance value.")
      .def(
          "sparse",
          [](const CouplingMatrices &self, pycanha::CouplingBlock block) {
            // A copy: the block may be uncompressed, which scipy cannot hold.
            CouplingMatrices::SparseRowMatrix matrix = self.sparse(block);
            matrix.makeCompressed();
            return matrix;
          },
          "block"_a, "Return a copy of one block as a scipy.sparse.csr_matrix.")
      .def("sources", &CouplingMatrices::sources, "block"_a,
           nb::rv_policy::reference_internal,
           "Who made each stored coupling of a block.")
      .def("solving", &CouplingMatrices::solving,
           "Whether a solve is running, during which a write changes values "
           "only.")
      .def("sparse_dd_copy", &CouplingMatrices::sparse_dd_copy,
           "Return a copy of the diffusive-diffusive coupling matrix.")
      .def("sparse_db_copy", &CouplingMatrices::sparse_db_copy,
           "Return a copy of the diffusive-boundary coupling matrix.")
      .def("sparse_bb_copy", &CouplingMatrices::sparse_bb_copy,
           "Return a copy of the boundary-boundary coupling matrix.")
      .def("compress", &CouplingMatrices::compress,
           "Put the three blocks in compressed storage, as a solver's "
           "initialize() does. It moves the stored values, so a value address "
           "taken before is lost; one taken after it stays valid until a "
           "coupling is inserted or removed.")
      .def_prop_ro("num_diff_diff_couplings",
                   &CouplingMatrices::get_num_diff_diff_couplings,
                   "Number of non-zero diffusive-diffusive couplings.")
      .def_prop_ro("num_diff_bound_couplings",
                   &CouplingMatrices::get_num_diff_bound_couplings,
                   "Number of non-zero diffusive-boundary couplings.")
      .def_prop_ro("num_bound_bound_couplings",
                   &CouplingMatrices::get_num_bound_bound_couplings,
                   "Number of non-zero boundary-boundary couplings.")
      .def_prop_ro("num_total_couplings",
                   &CouplingMatrices::get_num_total_couplings,
                   "Total number of non-zero couplings.")
      .def("get_idxs_and_coupling_value_from_coupling_idx",
           &CouplingMatrices::get_idxs_and_coupling_value_from_coupling_idx,
           "coupling_idx"_a,
           "Get (idx1, idx2, value) tuple from a flat coupling index.")
      .def("coupling_exists_from_idxs",
           &CouplingMatrices::coupling_exists_from_idxs, "idx1"_a, "idx2"_a,
           "Check whether a coupling exists between two internal indices.")
      .def("print_sparse", &CouplingMatrices::print_sparse,
           "Print the sparse matrices to the logger (debug).");
  bind_append_couplings(cls);
}

inline void CouplingSm_b(nb::module_ &m) {
  using pycanha::CouplingSm;
  nb::class_<CouplingSm>(m, "CouplingSm",
                         "A coupling between two nodes of any submodel.")
      .def(
          "__init__",
          [](CouplingSm *self, NodeNum node_1, NodeNum node_2, double value,
             SubmodelId submodel_1, SubmodelId submodel_2) {
            new (self) CouplingSm{.node_1 = node_1,
                                  .node_2 = node_2,
                                  .value = value,
                                  .submodel_1 = submodel_1,
                                  .submodel_2 = submodel_2};
          },
          "node_1"_a, "node_2"_a, "value"_a, nb::kw_only(), "submodel_1"_a,
          "submodel_2"_a, "Create a coupling.")
      .def_rw("node_1", &CouplingSm::node_1, "First node number.")
      .def_rw("node_2", &CouplingSm::node_2, "Second node number.")
      .def_rw("value", &CouplingSm::value,
              "Conductance value [W/K] or radiative exchange factor [m^2].")
      .def_rw("submodel_1", &CouplingSm::submodel_1, "Submodel of the first node.")
      .def_rw("submodel_2", &CouplingSm::submodel_2, "Submodel of the second node.");
}

constexpr const char *coupling_sm_doc =
    "The same for nodes of submodels, given by their ids (0 for ROOT). Both "
    "must be given.";

// The calls of the three coupling containers on one coupling between nodes of
// submodels. The ROOT overloads are bound before them.
template <typename Class> void bind_submodel_couplings(nb::class_<Class> &cls) {
  cls.def("source", nb::overload_cast<Index, Index>(&Class::source), "node_num_1"_a,
          "node_num_2"_a,
          "Who made the coupling between two nodes (an Origin), or None when it "
          "is not stored.\n\n"
          "The calls on one coupling are the user's, and the user's value always "
          "replaces the one that was there; add_couplings, set_values and "
          "append_couplings write as their `source` says. Outside a solve the "
          "value takes its writer as maker and removes a formula of a lower rank "
          "on the coupling. During a solve only the value changes. A write "
          "through an address changes no maker.")
      .def("source",
           nb::overload_cast<NodeNum, NodeNum, SubmodelId, SubmodelId>(&Class::source),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, coupling_sm_doc);
  using Value = double (Class::*)(NodeNum, NodeNum, SubmodelId, SubmodelId);
  using Write = void (Class::*)(NodeNum, NodeNum, double, SubmodelId, SubmodelId);
  cls.def("add_coupling", static_cast<Write>(&Class::add_coupling), "node_num_1"_a,
          "node_num_2"_a, "value"_a, nb::kw_only(), "submodel_1"_a, "submodel_2"_a,
          coupling_sm_doc)
      .def("get_coupling_value", static_cast<Value>(&Class::get_coupling_value),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, coupling_sm_doc)
      .def("set_coupling_value", static_cast<Write>(&Class::set_coupling_value),
           "node_num_1"_a, "node_num_2"_a, "value"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, coupling_sm_doc)
      .def(
          "get_coupling_value_pointer",
          [](Class &self, NodeNum node_num_1, NodeNum node_num_2, SubmodelId submodel_1,
             SubmodelId submodel_2) {
            return reinterpret_cast<std::uintptr_t>(self.get_coupling_value_ref(
                node_num_1, node_num_2, submodel_1, submodel_2));
          },
          "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a, "submodel_2"_a,
          coupling_sm_doc);
}

inline void Couplings_b(nb::module_ &m) {
  nb::class_<Couplings> cls(m, "Couplings",
                       "Generic coupling manager using user node numbers.\n\n"
                       "Wraps CouplingMatrices and translates between user node\n"
                       "numbers and internal indices. Supports multiple add\n"
                       "strategies: overwrite, sum, new-only.");
  cls.def(nb::init<std::shared_ptr<Nodes>>(), "nodes"_a,
           "Create a Couplings manager linked to a Nodes container.")
      .def(
          "get_coupling_matrices",
          [](Couplings &self) -> CouplingMatrices & {
            return self.get_coupling_matrices();
          },
          nb::rv_policy::reference_internal,
          "Return a reference to the underlying CouplingMatrices.")
      .def("get_coupling_value",
           nb::overload_cast<Index, Index>(&Couplings::get_coupling_value),
           "node_num_1"_a, "node_num_2"_a,
           "Get the conductance value between two nodes.")
      .def("set_coupling_value",
           nb::overload_cast<Index, Index, double>(&Couplings::set_coupling_value),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Set the conductance value between two nodes.")
      .def(
          "add_ovw_coupling",
          nb::overload_cast<Index, Index, double>(&Couplings::add_ovw_coupling),
          "node_num_1"_a, "node_num_2"_a, "value"_a,
          "Add or overwrite a coupling between two nodes.")
      .def("add_ovw_coupling",
           nb::overload_cast<const Coupling &>(&Couplings::add_ovw_coupling),
           "coupling"_a,
           "Add or overwrite a coupling from a Coupling object.")
      .def("add_ovw_coupling_verbose",
           nb::overload_cast<Index, Index, double>(
               &Couplings::add_ovw_coupling_verbose),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Add or overwrite a coupling (verbose logging).")
      .def("add_ovw_coupling_verbose",
           nb::overload_cast<const Coupling &>(
               &Couplings::add_ovw_coupling_verbose),
           "coupling"_a,
           "Add or overwrite a coupling from a Coupling object (verbose).")
      .def(
          "add_sum_coupling",
          nb::overload_cast<Index, Index, double>(&Couplings::add_sum_coupling),
          "node_num_1"_a, "node_num_2"_a, "value"_a,
          "Add a coupling, summing with any existing value.")
      .def("add_sum_coupling",
           nb::overload_cast<const Coupling &>(&Couplings::add_sum_coupling),
           "coupling"_a,
           "Add a coupling from a Coupling object, summing with existing.")
      .def("add_sum_coupling_verbose",
           nb::overload_cast<Index, Index, double>(
               &Couplings::add_sum_coupling_verbose),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Add a coupling, summing with existing (verbose logging).")
      .def("add_sum_coupling_verbose",
           nb::overload_cast<const Coupling &>(
               &Couplings::add_sum_coupling_verbose),
           "coupling"_a,
           "Add a coupling from a Coupling object, summing (verbose).")
      .def(
          "add_new_coupling",
          nb::overload_cast<Index, Index, double>(&Couplings::add_new_coupling),
          "node_num_1"_a, "node_num_2"_a, "value"_a,
          "Add a coupling only if it does not already exist.")
      .def("add_new_coupling",
           nb::overload_cast<const Coupling &>(&Couplings::add_new_coupling),
           "coupling"_a,
           "Add a coupling from a Coupling object only if new.")
      .def("add_coupling",
           nb::overload_cast<Index, Index, double>(&Couplings::add_coupling),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Add a coupling between two nodes.")
      .def("add_coupling",
           nb::overload_cast<const Coupling &>(&Couplings::add_coupling),
           "coupling"_a,
           "Add a coupling from a Coupling object.")
      .def(
          "get_coupling_value_pointer",
          [](Couplings &self, Index node_num_1, Index node_num_2) {
            return reinterpret_cast<std::uintptr_t>(
                self.get_coupling_value_ref(node_num_1, node_num_2));
          },
          "node_num_1"_a, "node_num_2"_a,
          "Memory address of the coupling value for formula binding.")
      .def("get_coupling_value_address",
           nb::overload_cast<Index, Index>(&Couplings::get_coupling_value_address),
           "node_num_1"_a, "node_num_2"_a,
           "Memory address (as int) of the coupling value.")
      .def("coupling_exists",
           nb::overload_cast<Index, Index>(&Couplings::coupling_exists),
           "node_num_1"_a, "node_num_2"_a,
           "Check whether a coupling exists between two nodes.")
      .def("get_coupling_from_coupling_idx",
           &Couplings::get_coupling_from_coupling_idx, "idx"_a,
           "The coupling at a position of the storage. Raises RuntimeError "
           "when one of its nodes belongs to a submodel: use "
           "get_coupling_sm_from_coupling_idx().")
      .def("get_coupling_sm_from_coupling_idx",
           &Couplings::get_coupling_sm_from_coupling_idx, "idx"_a,
           "The coupling at a position of the storage with the submodels of its "
           "nodes, or None for a bad position.");
  bind_submodel_couplings(cls);
  using Write = void (Couplings::*)(NodeNum, NodeNum, double, SubmodelId, SubmodelId);
  const auto def_write = [&cls](const char *name, Write write) {
    cls.def(name, write, "node_num_1"_a, "node_num_2"_a, "value"_a, nb::kw_only(),
            "submodel_1"_a, "submodel_2"_a, coupling_sm_doc);
  };
  def_write("add_ovw_coupling", &Couplings::add_ovw_coupling);
  def_write("add_ovw_coupling_verbose", &Couplings::add_ovw_coupling_verbose);
  def_write("add_sum_coupling", &Couplings::add_sum_coupling);
  def_write("add_sum_coupling_verbose", &Couplings::add_sum_coupling_verbose);
  def_write("add_new_coupling", &Couplings::add_new_coupling);
  cls.def("get_coupling_value_address",
          nb::overload_cast<NodeNum, NodeNum, SubmodelId, SubmodelId>(
              &Couplings::get_coupling_value_address),
          "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
          "submodel_2"_a, coupling_sm_doc)
      .def("coupling_exists",
           nb::overload_cast<NodeNum, NodeNum, SubmodelId, SubmodelId>(
               &Couplings::coupling_exists),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, coupling_sm_doc);
  bind_bulk_couplings(cls);
}

inline void ConductiveCouplings_b(nb::module_ &m) {
  nb::class_<ConductiveCouplings> cls(m, "ConductiveCouplings",
                                  "Container for conductive (linear) couplings GL.\n\n"
                                  "Heat flow: Q = GL * (T1 - T2).");
  cls.def(nb::init<std::shared_ptr<Nodes>>(), "nodes"_a,
           "Create conductive couplings linked to a Nodes container.")
      .def("add_coupling",
           nb::overload_cast<Index, Index, double>(
               &ConductiveCouplings::add_coupling),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Add a conductive coupling [W/K] between two nodes.")
      .def("add_coupling",
           nb::overload_cast<const Coupling &>(
               &ConductiveCouplings::add_coupling),
           "coupling"_a,
           "Add a conductive coupling from a Coupling object.")
      .def("set_coupling_value",
           nb::overload_cast<Index, Index, double>(&ConductiveCouplings::set_coupling_value),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Set the conductive coupling value [W/K] between two nodes.")
      .def("get_coupling_value",
           nb::overload_cast<Index, Index>(&ConductiveCouplings::get_coupling_value),
           "node_num_1"_a, "node_num_2"_a,
           "Get the conductive coupling value [W/K] between two nodes.");
  cls.def(
      "matrices", [](ConductiveCouplings &self) -> CouplingMatrices & { return self.matrices(); },
      nb::rv_policy::reference_internal,
      "The underlying CouplingMatrices (the conductive couplings by internal "
      "node index), as a reference into this container.");
  cls.def(
      "get_coupling_value_pointer",
      [](ConductiveCouplings &self, Index node_num_1, Index node_num_2) {
        return reinterpret_cast<std::uintptr_t>(
            self.get_coupling_value_ref(node_num_1, node_num_2));
      },
      "node_num_1"_a, "node_num_2"_a,
      "Memory address of the coupling value, 0 when the coupling is not stored. "
      "Any call that inserts a coupling or compresses the storage may move it.");
  bind_submodel_couplings(cls);
  bind_bulk_couplings(cls);
}

inline void RadiativeCouplings_b(nb::module_ &m) {
  nb::class_<RadiativeCouplings> cls(m, "RadiativeCouplings",
                                 "Container for radiative (T^4) couplings GR.\n\n"
                                 "Heat flow: Q = GR * sigma * (T1^4 - T2^4).");
  cls.def(nb::init<std::shared_ptr<Nodes>>(), "nodes"_a,
           "Create radiative couplings linked to a Nodes container.")
      .def("add_coupling",
           nb::overload_cast<Index, Index, double>(
               &RadiativeCouplings::add_coupling),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Add a radiative coupling [m^2] between two nodes.")
      .def("add_coupling",
           nb::overload_cast<const Coupling &>(
               &RadiativeCouplings::add_coupling),
           "coupling"_a,
           "Add a radiative coupling from a Coupling object.")
      .def("set_coupling_value",
           nb::overload_cast<Index, Index, double>(&RadiativeCouplings::set_coupling_value),
           "node_num_1"_a, "node_num_2"_a, "value"_a,
           "Set the radiative coupling value [m^2] between two nodes.")
      .def("get_coupling_value",
           nb::overload_cast<Index, Index>(&RadiativeCouplings::get_coupling_value),
           "node_num_1"_a, "node_num_2"_a,
           "Get the radiative coupling value [m^2] between two nodes.");
  cls.def(
      "matrices", [](RadiativeCouplings &self) -> CouplingMatrices & { return self.matrices(); },
      nb::rv_policy::reference_internal,
      "The underlying CouplingMatrices (the radiative couplings by internal "
      "node index), as a reference into this container.");
  cls.def(
      "get_coupling_value_pointer",
      [](RadiativeCouplings &self, Index node_num_1, Index node_num_2) {
        return reinterpret_cast<std::uintptr_t>(
            self.get_coupling_value_ref(node_num_1, node_num_2));
      },
      "node_num_1"_a, "node_num_2"_a,
      "Memory address of the coupling value, 0 when the coupling is not stored. "
      "Any call that inserts a coupling or compresses the storage may move it.");
  bind_submodel_couplings(cls);
  bind_bulk_couplings(cls);
}

inline void register_couplings(nb::module_ &m) {
  Coupling_b(m);
  CouplingSm_b(m);
  CouplingSources_b(m);
  CouplingMatrices_b(m);
  Couplings_b(m);
  ConductiveCouplings_b(m);
  RadiativeCouplings_b(m);
}

} // namespace pycanha::bindings::tmm
