#pragma once

#include <nanobind/nanobind.h>

#include "pycanha-core/utils/threads.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::utils {

// The two process-wide thread counts of pycanha-core.
inline void register_threads(nb::module_ &m) {
  m.def("solver_threads", &pycanha::solver_threads,
        "Threads of the solvers (MKL and OpenMP inside them) and of the "
        "formulas. A solver's `threads` setting overrides it for that solver. "
        "Default: MKL's own setting in builds with MKL (MKL_NUM_THREADS, else "
        "the physical cores), the physical cores otherwise.");
  m.def("application_threads", &pycanha::application_threads,
        "Threads of the rest: the boolean cuts of the geometry, the conduction "
        "network and node areas built from it, and the assembly of the "
        "radiative matrices. Default: every logical CPU.");
  m.def("set_threads", &pycanha::set_threads, "threads"_a,
        "Set both thread counts for the whole process; 0 restores both "
        "defaults. Raises ValueError for a negative count.");
  m.def("set_solver_threads", &pycanha::set_solver_threads, "threads"_a,
        "Set the solver threads, whatever set_threads() did before; 0 restores "
        "its default. Raises ValueError for a negative count.");
  m.def("set_application_threads", &pycanha::set_application_threads, "threads"_a,
        "Set the application threads, whatever set_threads() did before; 0 "
        "restores its default. Raises ValueError for a negative count.");
  m.def("physical_cores", &pycanha::physical_cores,
        "The physical cores the process may run on: those with at least one "
        "logical CPU in its CPU affinity.");
}

} // namespace pycanha::bindings::utils
