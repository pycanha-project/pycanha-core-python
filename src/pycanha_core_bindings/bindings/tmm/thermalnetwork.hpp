#pragma once

#include <memory>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "bindings/tmm/bulk.hpp"
#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

using pycanha::ConductiveCouplings;
using pycanha::CouplingMatrices;
using pycanha::Node;
using pycanha::Nodes;
using pycanha::RadiativeCouplings;
using pycanha::StructureVersions;
using pycanha::ThermalNetwork;

namespace pycanha::bindings::tmm {

inline void StructureVersions_b(nb::module_ &m) {
  nb::class_<StructureVersions> cls(
      m, "StructureVersions",
      "Structure versions of the three parts of a network: the nodes (see "
      "Nodes.structure_version) and the conductive and radiative coupling "
      "patterns (see CouplingMatrices.structure_version). Two equal snapshots "
      "of one network mean the same nodes in the same order and the same "
      "stored couplings; values may differ.");
  cls.def_ro("nodes", &StructureVersions::nodes, "Structure version of the nodes.")
      .def_ro("conductive", &StructureVersions::conductive,
              "Structure version of the conductive coupling pattern.")
      .def_ro("radiative", &StructureVersions::radiative,
              "Structure version of the radiative coupling pattern.");
  utils::def_value_eq<StructureVersions>(cls);
}

// The heat flows of the network and of the model.
template <typename Class> void bind_flows(nb::class_<Class> &cls) {
  using Numbers = std::vector<pycanha::Index>;
  using PairFlow = double (Class::*)(pycanha::Index, pycanha::Index);
  using GroupFlow = double (Class::*)(const Numbers &, const Numbers &);
  using PairFlowSm = double (Class::*)(NodeNum, NodeNum, SubmodelId, SubmodelId);
  using GroupFlowSm = double (Class::*)(const std::vector<NodeNum> &,
                                        const std::vector<NodeNum> &, SubmodelId,
                                        SubmodelId);
  const char *pair_sm_doc =
      "The same for nodes of submodels, given by their ids (0 for ROOT).";
  const char *group_sm_doc =
      "The same from the nodes node_nums_2 of submodel_2 into the nodes "
      "node_nums_1 of submodel_1.";
  cls.def("flow_conductive", static_cast<PairFlow>(&Class::flow_conductive),
          "node_num_1"_a, "node_num_2"_a,
          "Conductive heat flow [W] from the second node into the first.")
      .def("flow_conductive", static_cast<GroupFlow>(&Class::flow_conductive),
           "node_nums_1"_a, "node_nums_2"_a,
           "Total conductive heat flow [W] from the second group of nodes into "
           "the first.")
      .def("flow_conductive", static_cast<PairFlowSm>(&Class::flow_conductive),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, pair_sm_doc)
      .def("flow_conductive", static_cast<GroupFlowSm>(&Class::flow_conductive),
           "node_nums_1"_a, "node_nums_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, group_sm_doc)
      .def("flow_radiative", static_cast<PairFlow>(&Class::flow_radiative),
           "node_num_1"_a, "node_num_2"_a,
           "Radiative heat flow [W] from the second node into the first.")
      .def("flow_radiative", static_cast<GroupFlow>(&Class::flow_radiative),
           "node_nums_1"_a, "node_nums_2"_a,
           "Total radiative heat flow [W] from the second group of nodes into the "
           "first.")
      .def("flow_radiative", static_cast<PairFlowSm>(&Class::flow_radiative),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, pair_sm_doc)
      .def("flow_radiative", static_cast<GroupFlowSm>(&Class::flow_radiative),
           "node_nums_1"_a, "node_nums_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, group_sm_doc);
}

inline void ThermalNetwork_b(nb::module_ &m) {
  nb::class_<ThermalNetwork> cls(m, "ThermalNetwork",
                             "Thermal network combining nodes, conductive\n"
                             "couplings, and radiative couplings.");
  cls.def(nb::init<>(), "Create an empty thermal network.")
      .def(
          nb::init<std::shared_ptr<Nodes>, std::shared_ptr<ConductiveCouplings>,
                   std::shared_ptr<RadiativeCouplings>>(),
          "nodes"_a, "conductive"_a, "radiative"_a,
          "Create a thermal network from existing components.")
      .def("add_node", nb::overload_cast<Node &>(&ThermalNetwork::add_node), "node"_a,
           "Add a node to the network.")
      .def("add_node", nb::overload_cast<Node &, SubmodelId>(&ThermalNetwork::add_node),
           "node"_a, nb::kw_only(), "submodel"_a, "Add a node to a submodel.")
      .def("remove_node",
           nb::overload_cast<pycanha::Index>(&ThermalNetwork::remove_node), "node_num"_a,
           "Remove a node from the network by user node number.")
      .def("remove_node",
           nb::overload_cast<NodeNum, SubmodelId>(&ThermalNetwork::remove_node),
           "node_num"_a, nb::kw_only(), "submodel"_a, "Remove a node of a submodel.")
      .def("synchronize_structure", &ThermalNetwork::synchronize_structure,
           "Size both coupling containers to the current nodes. Nodes appended "
           "at the end of their block grow them lazily, and the solvers do this "
           "at initialize(), so a call is only needed before reading the "
           "coupling matrices directly.")
      .def_prop_ro(
          "nodes", [](ThermalNetwork &self) -> Nodes & { return self.nodes(); },
          nb::rv_policy::reference_internal,
          "Reference to the Nodes container.")
      .def_prop_ro(
          "conductive_couplings",
          [](ThermalNetwork &self) -> ConductiveCouplings & {
            return self.conductive_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the ConductiveCouplings container.")
      .def_prop_ro(
          "radiative_couplings",
          [](ThermalNetwork &self) -> RadiativeCouplings & {
            return self.radiative_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the RadiativeCouplings container.")
      .def(
          "conductive_matrices",
          [](ThermalNetwork &self) -> CouplingMatrices & { return self.conductive_matrices(); },
          nb::rv_policy::reference_internal,
          "The CouplingMatrices of the conductive couplings, sized to the "
          "current nodes, as a reference into the network.")
      .def(
          "radiative_matrices",
          [](ThermalNetwork &self) -> CouplingMatrices & { return self.radiative_matrices(); },
          nb::rv_policy::reference_internal,
          "The CouplingMatrices of the radiative couplings, sized to the "
          "current nodes, as a reference into the network.")
      .def("structure_versions", &ThermalNetwork::structure_versions,
           "Snapshot of the structure versions of the nodes and both coupling "
           "containers.")
      .def_prop_ro(
          "nodes_ptr",
          static_cast<std::shared_ptr<Nodes> (ThermalNetwork::*)() noexcept>(
              &ThermalNetwork::nodes_ptr),
          "Shared pointer to the Nodes container.");
  bind_flows(cls);
  bind_add_nodes(cls);
}

inline void register_thermalnetwork(nb::module_ &m) {
  StructureVersions_b(m);
  ThermalNetwork_b(m);
}

} // namespace pycanha::bindings::tmm
