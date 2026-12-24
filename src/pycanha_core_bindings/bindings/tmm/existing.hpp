#pragma once

#include <string>

#include <nanobind/nanobind.h>

#include "pycanha-core/tmm/networkmerge.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

// How a computation treats what the user or a file already gave. Registered
// before the options that hold these types as default arguments.
inline void register_existing_data(nb::module_ &m) {
  nb::enum_<ExistingValues>(
      m, "ExistingValues",
      "What a generator does with a value that the user or a file gave to "
      "something it makes again: a coupling, or the capacity or the position "
      "of a node.")
      .value("KEEP", ExistingValues::keep,
             "The user's or the file's value stays; the generator's is dropped.")
      .value("REPLACE_ZERO", ExistingValues::replace_zero,
             "A value of exactly 0 is replaced by the generator's; any other "
             "stays. Formulas stay.")
      .value("REPLACE_ALL", ExistingValues::replace_all,
             "Every such value is replaced by the generator's, and a formula of "
             "the user or a file on anything the generator writes is deleted.");

  nb::enum_<LostItems>(
      m, "LostItems",
      "What a generator does when the nodes it no longer makes are used by "
      "something of the user or a file: a coupling with an end on one of them, "
      "or a formula that writes or reads one of them, or a coupling of the "
      "generator that it no longer makes.")
      .value("RAISE", LostItems::raise,
             "ValueError, listing them; nothing is written.")
      .value("DROP", LostItems::drop,
             "They are removed too, with one WARN giving the counts.");

  nb::enum_<SharedNodes>(m, "SharedNodes",
                         "What a generator does with a node number that the user "
                         "or a file also made.")
      .value("RAISE", SharedNodes::raise,
             "ValueError, listing them; nothing is written.")
      .value("SHARE", SharedNodes::share,
             "The node has both makers. It keeps its type and the values of a "
             "higher rank, and takes the generator's couplings and its other "
             "values.");

  const ExistingDataOptions defaults{};
  nb::class_<ExistingDataOptions>(
      m, "ExistingDataOptions",
      "How a generator's build treats what a model that is not empty already "
      "holds. The three options are independent.")
      .def(
          "__init__",
          [](ExistingDataOptions *self, ExistingValues values, LostItems lost_items,
             SharedNodes shared_nodes) {
            new (self) ExistingDataOptions{.values = values,
                                           .lost_items = lost_items,
                                           .shared_nodes = shared_nodes};
          },
          "values"_a = defaults.values, "lost_items"_a = defaults.lost_items,
          "shared_nodes"_a = defaults.shared_nodes, "Create the options.")
      .def_rw("values", &ExistingDataOptions::values,
              "Values of the user or a file on what the generator makes again.")
      .def_rw("lost_items", &ExistingDataOptions::lost_items,
              "Couplings and formulas of the user or a file that use what the "
              "generator no longer makes.")
      .def_rw("shared_nodes", &ExistingDataOptions::shared_nodes,
              "Node numbers that the user or a file also made.")
      .def("__repr__", [](nb::handle self) {
        const nb::object values = self.attr("values");
        const nb::object lost_items = self.attr("lost_items");
        const nb::object shared_nodes = self.attr("shared_nodes");
        return "ExistingDataOptions(values=" + std::string(nb::repr(values).c_str()) +
               ", lost_items=" + nb::repr(lost_items).c_str() +
               ", shared_nodes=" + nb::repr(shared_nodes).c_str() + ")";
      });

  nb::class_<ExistingDataReport>(
      m, "ExistingDataReport",
      "What a generator's build did to a model that was not empty. All zero, "
      "and `merged` False, for a build into an empty model.")
      .def_ro("merged", &ExistingDataReport::merged,
              "The model held nodes or conductive couplings, and the build was "
              "merged into them.")
      .def_ro("in_place", &ExistingDataReport::in_place,
              "The model already held every node and coupling the generator "
              "makes, and none of the generator that it no longer makes: only "
              "values were written, and a solver initialised before can go on.")
      .def_ro("nodes_added", &ExistingDataReport::nodes_added,
              "Nodes the generator makes that were not in the model.")
      .def_ro("nodes_removed", &ExistingDataReport::nodes_removed,
              "Nodes that only the generator made and that it no longer makes. "
              "They went with their couplings.")
      .def_ro("nodes_released", &ExistingDataReport::nodes_released,
              "Nodes that the generator and the user or a file made, and that "
              "the generator no longer makes. They stay, and their values of the "
              "generator are reset to 0.")
      .def_ro("nodes_shared", &ExistingDataReport::nodes_shared,
              "Nodes the generator makes that the user or a file also made (see "
              "SharedNodes.SHARE).")
      .def_ro("couplings_added", &ExistingDataReport::couplings_added,
              "Couplings of the generator that were not stored.")
      .def_ro("couplings_removed", &ExistingDataReport::couplings_removed,
              "Couplings of the generator that it no longer makes, and computed "
              "couplings with an end on a removed node.")
      .def_ro("user_values_kept", &ExistingDataReport::user_values_kept,
              "Values of the user on something the generator makes, which stayed.")
      .def_ro("file_values_kept", &ExistingDataReport::file_values_kept,
              "The same for the values of a file.")
      .def_ro("values_replaced", &ExistingDataReport::values_replaced,
              "Values of the user or a file that the generator's replaced.")
      .def_ro("formulas_removed", &ExistingDataReport::formulas_removed,
              "Formulas of the generator, all removed, and formulas of other "
              "generators on what went.")
      .def_ro("formulas_deleted", &ExistingDataReport::formulas_deleted,
              "Formulas of the user or a file deleted by "
              "ExistingValues.REPLACE_ALL.")
      .def_ro("lost_items_dropped", &ExistingDataReport::lost_items_dropped,
              "Couplings and formulas of the user or a file removed by "
              "LostItems.DROP.");

  nb::class_<ExistingCouplingOptions>(
      m, "ExistingCouplingOptions",
      "How a radiative computation treats the radiative couplings that the "
      "user or a file already gave.")
      .def(
          "__init__",
          [](ExistingCouplingOptions *self, ExistingValues values) {
            new (self) ExistingCouplingOptions{.values = values};
          },
          "values"_a = ExistingCouplingOptions{}.values, "Create the options.")
      .def_rw("values", &ExistingCouplingOptions::values, "What happens to their values.")
      .def("__repr__", [](nb::handle self) {
        const nb::object values = self.attr("values");
        return "ExistingCouplingOptions(values=" + std::string(nb::repr(values).c_str()) + ")";
      });

  nb::class_<ExistingCouplingReport>(
      m, "ExistingCouplingReport",
      "What a radiative computation did to the radiative couplings of the user "
      "or a file between nodes that it couples.")
      .def_ro("user_values_kept", &ExistingCouplingReport::user_values_kept,
              "Values of the user which stayed.")
      .def_ro("file_values_kept", &ExistingCouplingReport::file_values_kept,
              "Values of a file which stayed.")
      .def_ro("values_replaced", &ExistingCouplingReport::values_replaced,
              "Values of the user or a file that the computed ones replaced.")
      .def_ro("formulas_deleted", &ExistingCouplingReport::formulas_deleted,
              "Formulas of the user or a file deleted by "
              "ExistingValues.REPLACE_ALL.");
}

} // namespace pycanha::bindings::tmm
