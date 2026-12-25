#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings/tmm/bulk.hpp"
#include "bindings/utils/stored_doc.hpp"
#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Nodes;
using pycanha::NodeType;

namespace pycanha::bindings::tmm {

inline void Node_b(nb::module_ &m) {
  nb::enum_<NodeType>(m, "NodeType",
                      "Thermal node type: DIFFUSIVE or BOUNDARY.")
      .value("DIFFUSIVE", NodeType::DIFFUSIVE_NODE,
             "Diffusive node with thermal capacity.")
      .value("BOUNDARY", NodeType::BOUNDARY_NODE,
             "Boundary node with fixed temperature.")
      .export_values();

  nb::class_<Node>(
      m, "Node",
      "Thermal node representing a lumped thermal element.\n\n"
      "A node stores temperature, thermal capacity, heat loads,\n"
      "optical properties, area, and position. It can be standalone\n"
      "or associated with a Nodes container.")
      .def(nb::init<NodeNum>(), "node_num"_a,
           "Create a standalone node with the given user node number.")
      .def(nb::init<const Node &>(), "other"_a, "Copy constructor.")
      .def_prop_rw("node_num", &Node::get_node_num, &Node::set_node_num,
                   "User-assigned node number.")
      .def_prop_ro("submodel", &Node::get_submodel,
                   "Id of the submodel of a node of a container; 0 (ROOT) for a "
                   "standalone node.")
      .def_prop_rw(
          "type",
          [](Node &self) { return static_cast<NodeType>(self.get_type()); },
          [](Node &self, NodeType node_type) {
            self.set_type(static_cast<char>(node_type));
          },
          "Node type (DIFFUSIVE or BOUNDARY).")
      .def_prop_rw("T", &Node::get_T, &Node::set_T, "Node temperature [K].")
      .def_prop_rw("C", &Node::get_C, &Node::set_C, "Thermal capacity [J/K].")
      .def_prop_rw("capacity", &Node::get_C, &Node::set_C,
                   "Alias for C (thermal capacity) [J/K].")
      .def_prop_rw("qs", &Node::get_qs, &Node::set_qs, "Solar heat load [W].")
      .def_prop_rw("qa", &Node::get_qa, &Node::set_qa, "Albedo heat load [W].")
      .def_prop_rw("qe", &Node::get_qe, &Node::set_qe,
                   "Earth IR heat load [W].")
      .def_prop_rw("qi", &Node::get_qi, &Node::set_qi,
                   "Internal dissipation heat load [W].")
      .def_prop_rw("qr", &Node::get_qr, &Node::set_qr,
                   "Other (residual) heat load [W].")
      .def_prop_rw("a", &Node::get_a, &Node::set_a, "Node area [m^2].")
      .def_prop_rw("fx", &Node::get_fx, &Node::set_fx, "Node X coordinate [m].")
      .def_prop_rw("fy", &Node::get_fy, &Node::set_fy, "Node Y coordinate [m].")
      .def_prop_rw("fz", &Node::get_fz, &Node::set_fz, "Node Z coordinate [m].")
      .def_prop_rw("eps", &Node::get_eps, &Node::set_eps, "IR emissivity [-].")
      .def_prop_rw("aph", &Node::get_aph, &Node::set_aph,
                   "Solar absorptivity [-].")
      .def(
          "int_node_num",
          [](Node &self) {
            return self.get_int_node_num().value_or(-1);
          },
          "Return the internal (solver) node index, or -1 if standalone.")
      .def(
          "parent_pointer",
          [](Node &self) { return self.get_parent_pointer().lock(); },
          nb::rv_policy::reference, nb::sig("def parent_pointer(self) -> Nodes | None"),
          "Return the parent Nodes container, or None if standalone.")
      .def("parent_pointer_address", &Node::get_int_parent_pointer,
           "Memory address of the parent Nodes container.");
}

// The calls of one quantity of a node: get, set and the address of the value.
struct NodeValueCalls {
  double (Nodes::*get)(NodeNum);
  bool (Nodes::*set)(NodeNum, double);
  double *(Nodes::*value_ref)(NodeNum);
};

// The same for a node of a submodel.
struct NodeValueCallsSm {
  double (Nodes::*get)(NodeNum, SubmodelId);
  bool (Nodes::*set)(NodeNum, double, SubmodelId);
  double *(Nodes::*value_ref)(NodeNum, SubmodelId);
};

struct NodeValueNames {
  const char *get;
  const char *set;
  const char *pointer;
};

// The ROOT overload of each call comes first: nanobind tries the overloads in
// order, so a call without a submodel costs the same as with that overload
// alone.
inline void bind_node_value(nb::class_<Nodes> &cls, const NodeValueNames &names,
                            const std::string &quantity,
                            const NodeValueCalls &calls,
                            const NodeValueCallsSm &calls_sm) {
  using utils::stored_doc;
  cls.def(names.get, calls.get, "node_num"_a,
          stored_doc("Get " + quantity + " of a node."))
      .def(names.set, calls.set, "node_num"_a, "value"_a,
           stored_doc("Set " + quantity +
                      " of a node. False when the node does not exist."))
      .def(
          names.pointer,
          [value_ref = calls.value_ref](Nodes &self, NodeNum node_num) {
            return reinterpret_cast<std::uintptr_t>((self.*value_ref)(node_num));
          },
          "node_num"_a,
          stored_doc("Memory address of the " + quantity +
                     " of a node (0 when the node does not exist). It is lost "
                     "when a node is added, removed or moved."));

  const char *of_a_submodel = "The same for a node of a submodel, given by its id.";
  cls.def(names.get, calls_sm.get, "node_num"_a, nb::kw_only(), "submodel"_a,
          of_a_submodel)
      .def(names.set, calls_sm.set, "node_num"_a, "value"_a, nb::kw_only(),
           "submodel"_a, of_a_submodel)
      .def(
          names.pointer,
          [value_ref = calls_sm.value_ref](Nodes &self, NodeNum node_num,
                                           SubmodelId submodel) {
            return reinterpret_cast<std::uintptr_t>((self.*value_ref)(node_num, submodel));
          },
          "node_num"_a, nb::kw_only(), "submodel"_a, of_a_submodel);
}

inline void bind_node_values(nb::class_<Nodes> &cls) {
  bind_node_value(cls, {"get_T", "set_T", "get_T_value_pointer"}, "temperature [K]",
                  {&Nodes::get_T, &Nodes::set_T, &Nodes::get_T_value_ref},
                  {&Nodes::get_T, &Nodes::set_T, &Nodes::get_T_value_ref});
  bind_node_value(cls, {"get_C", "set_C", "get_C_value_pointer"}, "thermal capacity [J/K]",
                  {&Nodes::get_C, &Nodes::set_C, &Nodes::get_C_value_ref},
                  {&Nodes::get_C, &Nodes::set_C, &Nodes::get_C_value_ref});
  bind_node_value(cls, {"get_qs", "set_qs", "get_qs_value_pointer"}, "solar heat load [W]",
                  {&Nodes::get_qs, &Nodes::set_qs, &Nodes::get_qs_value_ref},
                  {&Nodes::get_qs, &Nodes::set_qs, &Nodes::get_qs_value_ref});
  bind_node_value(cls, {"get_qa", "set_qa", "get_qa_value_pointer"}, "albedo heat load [W]",
                  {&Nodes::get_qa, &Nodes::set_qa, &Nodes::get_qa_value_ref},
                  {&Nodes::get_qa, &Nodes::set_qa, &Nodes::get_qa_value_ref});
  bind_node_value(cls, {"get_qe", "set_qe", "get_qe_value_pointer"}, "Earth IR heat load [W]",
                  {&Nodes::get_qe, &Nodes::set_qe, &Nodes::get_qe_value_ref},
                  {&Nodes::get_qe, &Nodes::set_qe, &Nodes::get_qe_value_ref});
  bind_node_value(cls, {"get_qi", "set_qi", "get_qi_value_pointer"},
                  "internal dissipation heat load [W]",
                  {&Nodes::get_qi, &Nodes::set_qi, &Nodes::get_qi_value_ref},
                  {&Nodes::get_qi, &Nodes::set_qi, &Nodes::get_qi_value_ref});
  bind_node_value(cls, {"get_qr", "set_qr", "get_qr_value_pointer"},
                  "other (residual) heat load [W]",
                  {&Nodes::get_qr, &Nodes::set_qr, &Nodes::get_qr_value_ref},
                  {&Nodes::get_qr, &Nodes::set_qr, &Nodes::get_qr_value_ref});
  bind_node_value(cls, {"get_a", "set_a", "get_a_value_pointer"}, "area [m^2]",
                  {&Nodes::get_a, &Nodes::set_a, &Nodes::get_a_value_ref},
                  {&Nodes::get_a, &Nodes::set_a, &Nodes::get_a_value_ref});
  bind_node_value(cls, {"get_fx", "set_fx", "get_fx_value_pointer"}, "X coordinate [m]",
                  {&Nodes::get_fx, &Nodes::set_fx, &Nodes::get_fx_value_ref},
                  {&Nodes::get_fx, &Nodes::set_fx, &Nodes::get_fx_value_ref});
  bind_node_value(cls, {"get_fy", "set_fy", "get_fy_value_pointer"}, "Y coordinate [m]",
                  {&Nodes::get_fy, &Nodes::set_fy, &Nodes::get_fy_value_ref},
                  {&Nodes::get_fy, &Nodes::set_fy, &Nodes::get_fy_value_ref});
  bind_node_value(cls, {"get_fz", "set_fz", "get_fz_value_pointer"}, "Z coordinate [m]",
                  {&Nodes::get_fz, &Nodes::set_fz, &Nodes::get_fz_value_ref},
                  {&Nodes::get_fz, &Nodes::set_fz, &Nodes::get_fz_value_ref});
  bind_node_value(cls, {"get_eps", "set_eps", "get_eps_value_pointer"}, "IR emissivity [-]",
                  {&Nodes::get_eps, &Nodes::set_eps, &Nodes::get_eps_value_ref},
                  {&Nodes::get_eps, &Nodes::set_eps, &Nodes::get_eps_value_ref});
  bind_node_value(cls, {"get_aph", "set_aph", "get_aph_value_pointer"}, "solar absorptivity [-]",
                  {&Nodes::get_aph, &Nodes::set_aph, &Nodes::get_aph_value_ref},
                  {&Nodes::get_aph, &Nodes::set_aph, &Nodes::get_aph_value_ref});
}

inline void NodeSources_b(nb::module_ &m) {
  using pycanha::NodeOwners;
  using pycanha::NodeQuantity;
  using pycanha::NodeSources;

  nb::enum_<NodeQuantity>(m, "NodeQuantity",
                          "The node quantities whose maker every node records. The "
                          "three coordinates are one, the position.")
      .value("T", NodeQuantity::T, "Initial temperature.")
      .value("C", NodeQuantity::C, "Thermal capacity.")
      .value("QS", NodeQuantity::QS, "Solar heat load.")
      .value("QA", NodeQuantity::QA, "Albedo heat load.")
      .value("QE", NodeQuantity::QE, "Earth IR heat load.")
      .value("QI", NodeQuantity::QI, "Internal heat load.")
      .value("QR", NodeQuantity::QR, "Other heat load.")
      .value("A", NodeQuantity::A, "Area.")
      .value("POSITION", NodeQuantity::POSITION, "X, Y and Z coordinates.")
      .value("EPS", NodeQuantity::EPS, "IR emissivity.")
      .value("APH", NodeQuantity::APH, "Solar absorptivity.");
  m.def("quantity_of", &pycanha::quantity_of, "attribute"_a,
        "The quantity a node attribute belongs to: FX, FY and FZ are the "
        "position.");

  nb::class_<NodeOwners> owners(
      m, "NodeOwners",
      "Who made a node. A node can have more than one maker: the user can add "
      "a node that the geometry also makes.");
  owners
      .def(
          "__init__",
          [](NodeOwners *self, bool geometry, bool file, bool user) {
            new (self) NodeOwners{.geometry = geometry, .file = file, .user = user};
          },
          "geometry"_a = false, "file"_a = false, "user"_a = false, "Create it.")
      .def_ro("geometry", &NodeOwners::geometry,
              "A generator, such as the conduction builder.")
      .def_ro("file", &NodeOwners::file, "A reader of a model file.")
      .def_ro("user", &NodeOwners::user, "The user.")
      .def("__repr__", [](const NodeOwners &self) {
        const auto text = [](bool value) { return value ? "True" : "False"; };
        return std::string("NodeOwners(geometry=") + text(self.geometry) +
               ", file=" + text(self.file) + ", user=" + text(self.user) + ")";
      });
  utils::def_value_eq<NodeOwners>(owners);

  nb::class_<NodeSources>(
      m, "NodeSources",
      "Who made each node and each of its quantities, by internal index (see "
      "Nodes.sources()). Read only.")
      .def("origin", &NodeSources::origin, "quantity"_a, "index"_a,
           "Who made a quantity of the node at an internal index. IndexError "
           "for a bad index.")
      .def("size", &NodeSources::size, "quantity"_a,
           "How many nodes the record of a quantity holds: one per node.")
      .def("owners", &NodeSources::owners, "index"_a,
           "Who made the node at an internal index. IndexError for a bad index.")
      .def("memory_bytes", &NodeSources::memory_bytes,
           "Bytes held, reserved capacity included.");
}

inline void Nodes_b(nb::module_ &m) {
  nb::class_<Nodes> cls(
      m, "Nodes",
      "Collection of thermal nodes.\n\n"
      "Temperatures and capacities are stored in dense vectors. Each heat\n"
      "load stores nothing while it is zero on every node, and one value\n"
      "per node from then on. The other attributes are sparse. Nodes are\n"
      "auto-sorted: diffusive nodes first, then boundary nodes.\n\n"
      "A node is identified by its number and its submodel. Every call means\n"
      "ROOT unless it is given `submodel`, an id from add_submodel(). For\n"
      "many nodes use the calls that take arrays (add_nodes, set_values,\n"
      "get_values, set_types): a call per node costs some tens of\n"
      "nanoseconds, and about 20 ns more with a submodel.");
  cls.def(nb::init<>(), "Create an empty Nodes container.")
      .def_prop_rw(
          "estimated_number_of_nodes",
          [](Nodes &self) { return self.estimated_number_of_nodes; },
          [](Nodes &self, int value) {
            self.estimated_number_of_nodes = value;
          },
          "Hint for pre-allocating internal storage.")
      .def("add_node", nb::overload_cast<Node &>(&Nodes::add_node), "node"_a,
           "Add a node to the container.")
      .def("add_node", nb::overload_cast<Node &, SubmodelId>(&Nodes::add_node),
           "node"_a, nb::kw_only(), "submodel"_a,
           "Add a node to a submodel. A submodel that does not exist takes no "
           "node, with an ERROR in the log.")
      .def("remove_node", nb::overload_cast<NodeNum>(&Nodes::remove_node),
           "node_num"_a, "Remove a node by its user node number.")
      .def("remove_node", nb::overload_cast<NodeNum, SubmodelId>(&Nodes::remove_node),
           "node_num"_a, nb::kw_only(), "submodel"_a, "Remove a node of a submodel.")
      .def("is_node", nb::overload_cast<NodeNum>(&Nodes::is_node, nb::const_),
           "node_num"_a, "Check whether a node with the given number exists.")
      .def("is_node",
           nb::overload_cast<NodeNum, SubmodelId>(&Nodes::is_node, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a,
           "Check whether a node of a submodel exists.")
      .def(
          "get_type",
          [](Nodes &self, NodeNum node_num) {
            return static_cast<NodeType>(self.get_type(node_num));
          },
          "node_num"_a, "Get the type of a node (DIFFUSIVE or BOUNDARY).")
      .def(
          "get_type",
          [](Nodes &self, NodeNum node_num, SubmodelId submodel) {
            return static_cast<NodeType>(self.get_type(node_num, submodel));
          },
          "node_num"_a, nb::kw_only(), "submodel"_a,
          "Get the type of a node of a submodel.")
      .def(
          "set_type",
          [](Nodes &self, NodeNum node_num, NodeType node_type) {
            return self.set_type(node_num, static_cast<char>(node_type));
          },
          "node_num"_a, "node_type"_a,
          "Set the type of a node (DIFFUSIVE or BOUNDARY). The node moves to "
          "the other block, which reorders every node and coupling once; for "
          "many nodes use set_types.")
      .def(
          "set_type",
          [](Nodes &self, NodeNum node_num, NodeType node_type, SubmodelId submodel) {
            return self.set_type(node_num, static_cast<char>(node_type), submodel);
          },
          "node_num"_a, "node_type"_a, nb::kw_only(), "submodel"_a,
          "Set the type of a node of a submodel.")
      .def("get_idx_from_node_num",
           nb::overload_cast<NodeNum>(&Nodes::get_idx_from_node_num, nb::const_),
           "node_num"_a,
           "Get internal index from user node number, or None if not found.")
      .def("get_idx_from_node_num",
           nb::overload_cast<NodeNum, SubmodelId>(&Nodes::get_idx_from_node_num,
                                                  nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a,
           "Get internal index of a node of a submodel, or None.")
      .def("get_node_num_from_idx", &Nodes::get_node_num_from_idx, "idx"_a,
           "Get user node number from internal index, or None if invalid. "
           "Raises RuntimeError when that node belongs to a submodel: use "
           "get_node_num_sm_from_idx().")
      .def("get_node_num_sm_from_idx", &Nodes::get_node_num_sm_from_idx, "idx"_a,
           "The (number, submodel) of the node at an internal index, or None.")
      .def("node_label_from_idx", &Nodes::node_label_from_idx, "idx"_a,
           "The node at an internal index as text: \"12\" in ROOT, \"panel:12\" "
           "in submodel \"panel\"; empty for a bad index.")
      .def("node_label", &Nodes::node_label, "node_num"_a, nb::kw_only(),
           "submodel"_a,
           "A node as text, as node_label_from_idx(). The node need not exist.")
      .def("submodels", [](const Nodes &self) { return self.submodels(); },
           "A copy of the registry of the submodels.")
      .def("has_submodel_nodes", &Nodes::has_submodel_nodes,
           "Whether any node belongs to a submodel other than ROOT.")
      .def("get_node_from_node_num",
           nb::overload_cast<NodeNum>(&Nodes::get_node_from_node_num),
           nb::rv_policy::move, "node_num"_a,
           "Get a Node object by user node number.")
      .def("get_node_from_node_num",
           nb::overload_cast<NodeNum, SubmodelId>(&Nodes::get_node_from_node_num),
           nb::rv_policy::move, "node_num"_a, nb::kw_only(), "submodel"_a,
           "Get a Node object of a submodel.")
      .def("get_node_from_idx", &Nodes::get_node_from_idx, nb::rv_policy::move,
           "idx"_a, "Get a Node object by internal index.")
      .def_prop_ro("num_nodes", &Nodes::get_num_nodes, "Total number of nodes.")
      .def_prop_ro("num_diff_nodes", &Nodes::get_num_diff_nodes,
                   "Number of diffusive nodes.")
      .def_prop_ro("num_bound_nodes", &Nodes::get_num_bound_nodes,
                   "Number of boundary nodes.")
      .def("is_mapped", &Nodes::is_mapped,
           "Check whether the internal node-number map is up to date.")
      .def("is_load_dense", &Nodes::is_load_dense, "attribute"_a,
           "True when the load (QS, QA, QE, QI or QR) stores one value per "
           "node, False when it stores nothing and every value reads as zero. "
           "False for any other attribute.");

  bind_node_values(cls);
  cls.def("owners", nb::overload_cast<NodeNum>(&Nodes::owners, nb::const_),
          "node_num"_a,
          "Who made a node (NodeOwners), or None when it does not exist. A node "
          "added one at a time is the user's.")
      .def("owners", nb::overload_cast<NodeNum, SubmodelId>(&Nodes::owners, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a,
           "The same for a node of a submodel, given by its id.")
      .def("source",
           nb::overload_cast<NodeNum, NodeAttribute>(&Nodes::source, nb::const_),
           "node_num"_a, "attribute"_a,
           "Who made a value of a node (an Origin), or None when the node does "
           "not exist. FX, FY and FZ share one maker, the position's.\n\n"
           "A value starts with the maker of its node, or Origin.NONE when "
           "nobody gave it. A setter (set_T, set_qi, ...) is the user's, and the "
           "user's value always replaces the one that was there; set_values and "
           "add_nodes write as their `source` says. Outside a solve the value "
           "takes its writer as maker and removes a formula of a lower rank on "
           "it. During a solve only the value changes. A write through an "
           "address (get_*_value_pointer) changes no maker. The maker of T is "
           "who set the initial temperature.")
      .def("source",
           nb::overload_cast<NodeNum, NodeAttribute, SubmodelId>(&Nodes::source,
                                                                 nb::const_),
           "node_num"_a, "attribute"_a, nb::kw_only(), "submodel"_a,
           "The same for a node of a submodel, given by its id.")
      .def("sources", &Nodes::sources, nb::rv_policy::reference_internal,
           "Who made every node and quantity, by internal index.")
      .def("solving", &Nodes::solving,
           "Whether a solve is running, during which a write changes values "
           "only.");
  bind_submodel_registry(cls);
  bind_add_nodes(cls);
  // After the array overloads: nanobind tries overloads in order, and a list
  // caster tried first would turn a large numpy array into a Python list
  // before rejecting it.
  cls.def(
      "add_nodes", [](Nodes &self, std::vector<Node> nodes) { self.add_nodes(nodes); }, "nodes"_a,
      "Add a list of Node objects, one bulk insertion per node type. For large "
      "models pass arrays instead.");
  bind_bulk_node_values(cls);
}

inline void register_nodes(nb::module_ &m) {
  register_submodels(m);
  register_bulk_types(m);
  NodeSources_b(m);
  Node_b(m);
  Nodes_b(m);
}

} // namespace pycanha::bindings::tmm
