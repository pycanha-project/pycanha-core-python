#pragma once

#include <memory>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings/solvers/solver.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::solvers {

constexpr const char *set_simulation_time_doc =
    "Set start_time, end_time, time_step and output_interval [s] at once. "
    "Raises ValueError for an end before the start, a time step that is not "
    "positive or a negative output interval.";

constexpr const char *output_model_doc =
    "The output model of the last initialize(), in the model's thermal data.";

inline void register_steady(nb::module_ &m) {
  using pycanha::ThermalMathematicalModel;
  using pycanha::solvers::Solver;
  using pycanha::solvers::SolverType;
  using pycanha::solvers::steady::SteadyState;

  nb::class_<SteadyState, Solver> cls(
      m, "SteadyState",
      "Steady state of the network.\n\n"
      "Newton linearisation of the radiation, assembled into a sparse matrix "
      "whose pattern is built once in initialize(), or into a dense one, and "
      "solved with a direct factorization (see the settings storage, backend, "
      "factorization, reuse_factors, pardiso, eigen). Each iteration "
      "refactorizes only when the matrix values differ from those of the last "
      "factorization, so the second iteration of a linear model, or a new "
      "solve of an unchanged model, costs one solve with the existing factors. "
      "The formulas run once before the first linear solve and then after each "
      "one, before the callbacks, so a new parameter value takes effect at "
      "once, and a value written by hand on the target of a formula is "
      "replaced when the solve starts. "
      "With fixed_couplings the couplings are read once per solve() and the "
      "matrices are not compared. With reuse_factors each iteration solves for "
      "the temperature change, A dT = b - A T, so the residual of the "
      "iteration on old factors stays in a change that shrinks as the solve "
      "converges.\n\n"
      "A singular matrix (a group of diffusive nodes without a path to a "
      "boundary node) is reported as an ERROR and leaves the temperatures of "
      "that solve untouched; a solve that does not converge within "
      "max_iterations logs a WARN and keeps the temperatures of its last "
      "iteration.");
  cls.def(nb::init<std::shared_ptr<ThermalMathematicalModel>>(), "tmm"_a,
          nb::keep_alive<1, 2>(), "Create a solver for a model, with unset settings.")
      .def_prop_ro("uses_cholesky", &SteadyState::uses_cholesky,
                   "The last initialize() chose a Cholesky factorization.")
      .def_prop_ro("num_factorizations", &SteadyState::num_factorizations,
                   "Numerical factorizations done by the last solve().")
      .def_prop_ro("iterations", &SteadyState::iterations,
                   "Iterations done by the last solve().");
  add_setting_attributes(cls, SolverType::STEADY_STATE);
}

inline void register_transient(nb::module_ &m) {
  using pycanha::DataModel;
  using pycanha::ThermalMathematicalModel;
  using pycanha::solvers::Solver;
  using pycanha::solvers::SolverType;
  using pycanha::solvers::transient::CrankNicolson;

  nb::class_<CrankNicolson, Solver> cls(
      m, "CrankNicolson",
      "Crank-Nicolson transient with the radiation linearised at every inner "
      "iteration, solved with a sparse or dense direct factorization.\n\n"
      "The time and output settings (start_time, end_time, time_step, "
      "output_interval, output_attributes, output_name) are read by "
      "initialize(), which also creates the output model in the thermal data; "
      "time_step is required. The factorization is LU, or Cholesky for a model "
      "without radiative couplings (see the setting factorization). Every "
      "inner iteration reads the couplings and the capacities again, so "
      "formulas and callbacks may change them during the run (capacity_scheme "
      "sets how a capacity that changes over a step is integrated); with "
      "fixed_couplings they are read once per solve() and the matrix is "
      "factorized again only when the temperatures change it. With "
      "reuse_factors each inner iteration solves for the temperature change, "
      "so the residual of the iteration on old factors does not stay in the "
      "temperatures. A step whose inner iterations do not converge within "
      "max_iterations keeps its last iteration and the run goes on: the first "
      "such step logs a WARN, the end of the run one summary WARN, and "
      "report() lists them.");
  cls.def(nb::init<std::shared_ptr<ThermalMathematicalModel>>(), "tmm"_a,
          nb::keep_alive<1, 2>(), "Create a solver for a model, with unset settings.")
      .def("set_simulation_time", &CrankNicolson::set_simulation_time, "start_time"_a,
           "end_time"_a, "time_step"_a, "output_interval"_a, set_simulation_time_doc)
      .def_prop_ro(
          "output_model",
          [](CrankNicolson &self) -> DataModel & { return self.output_model(); },
          nb::rv_policy::reference_internal, output_model_doc);
  add_setting_attributes(cls, SolverType::CRANK_NICOLSON);
}

// JacobianPropagation derives from CrankNicolson in C++, but its Python base
// is Solver: it must not inherit the attributes of the settings that do not
// apply to it (reuse_factors, reuse_tolerance). The CrankNicolson members it
// keeps are bound again here, through the derived type, because a method
// bound on CrankNicolson would not accept a Python object that does not
// derive from it.
inline void register_sensitivity(nb::module_ &m) {
  using pycanha::DataModel;
  using pycanha::ThermalMathematicalModel;
  using pycanha::solvers::Solver;
  using pycanha::solvers::SolverType;
  using pycanha::solvers::sensitivity::JacobianPropagation;

  nb::class_<JacobianPropagation, Solver> cls(
      m, "JacobianPropagation",
      "Crank-Nicolson transient that also propagates the derivatives of the "
      "diffusive temperatures with respect to the parameters selected in "
      "Formulas.parameters_with_derivatives.\n\n"
      "The derivatives are stored as the JAC attribute of the output model, at "
      "the same output times as the temperatures. The sensitivity solve uses "
      "the factors of the last step's matrix, so reuse_factors does not "
      "apply. A retracer cannot be attached.\n\n"
      "initialize() raises ValueError when no derivative parameter is "
      "selected, when a selected one is read by no formula of parameters only, "
      "and when a formula that also reads entities reads it: that formula has "
      "no derivatives. The derivatives come from the formulas initialize() "
      "reads, so solve() raises ModelChangedError when a formula was added, "
      "removed or moved after it, also by a callback.");
  cls.def(nb::init<std::shared_ptr<ThermalMathematicalModel>>(), "tmm"_a,
          nb::keep_alive<1, 2>(), "Create a solver for a model, with unset settings.")
      .def(
          "set_simulation_time",
          [](JacobianPropagation &self, double start_time, double end_time,
             double time_step, double output_interval) {
            self.set_simulation_time(start_time, end_time, time_step, output_interval);
          },
          "start_time"_a, "end_time"_a, "time_step"_a, "output_interval"_a,
          set_simulation_time_doc)
      .def_prop_ro(
          "output_model",
          [](JacobianPropagation &self) -> DataModel & { return self.output_model(); },
          nb::rv_policy::reference_internal, output_model_doc)
      .def_prop_ro("parameter_names", &JacobianPropagation::parameter_names,
                   "Parameters the parameter formulas depend on, in first-use order.")
      .def_prop_ro("derivative_parameter_names",
                   &JacobianPropagation::derivative_parameter_names,
                   "Parameters whose derivatives are propagated (the columns of JAC).");
  add_setting_attributes(cls, SolverType::JACOBIAN_PROPAGATION);
}

} // namespace pycanha::bindings::solvers
