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
