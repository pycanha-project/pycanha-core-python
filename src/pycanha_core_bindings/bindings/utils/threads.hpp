#pragma once

#include <nanobind/nanobind.h>

#include "pycanha-core/utils/threads.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::utils {

// The two process-wide thread counts, at the package root because they belong
// to no module.
inline void register_threads(nb::module_ &m) {
  m.def("solver_threads", &pycanha::solver_threads,
        "Threads of the solvers (MKL and OpenMP inside them) and of the "
        "formulas. The setting `threads` of a solver overrides it for that "
        "solver. The default is MKL's own setting in builds with MKL "
        "(MKL_NUM_THREADS, else the physical cores), the physical cores "
        "otherwise.");
  m.def("application_threads", &pycanha::application_threads,
        "Threads of everything else: the boolean cuts of the geometry, the "
        "conduction network built from it, the node areas and the assembly of "
        "the radiative matrices. The default is every logical CPU.");
  m.def("set_threads", &pycanha::set_threads, "threads"_a,
        "Set both counts, solver_threads() and application_threads(), for the "
        "whole process; 0 restores both defaults. ValueError for a negative "
        "count.");
  m.def("set_solver_threads", &pycanha::set_solver_threads, "threads"_a,
        "Set solver_threads(), whatever set_threads() did before; 0 restores "
        "its default. ValueError for a negative count.");
  m.def("set_application_threads", &pycanha::set_application_threads, "threads"_a,
        "Set application_threads(), whatever set_threads() did before; 0 "
        "restores its default. ValueError for a negative count.");
  m.def("physical_cores", &pycanha::physical_cores,
        "The physical cores the process may run on: those with at least one "
        "logical CPU in its CPU affinity. The logical CPUs when the system does "
        "not tell.");
}

} // namespace pycanha::bindings::utils
