#pragma once

#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings/solvers/solver.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/periodic_state.hpp"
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

constexpr const char *iteration_doc =
    "The iteration of the current time step: 0 in the solver_loop callback "
    "at the start of a step (and before the first step); k in the one before "
    "iteration k of the step's end; in after_timestep, the iterations the "
    "step took.";

inline void register_steady(nb::module_ &m) {
  using pycanha::ThermalMathematicalModel;
  using pycanha::bindings::utils::LogDrainGuard;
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
                   "Iterations done by the last solve().")
      .def("jacobian", &SteadyState::jacobian, nb::call_guard<LogDrainGuard>(),
           "Derivatives of the diffusive temperatures of the last solve() with "
           "respect to the parameters selected in "
           "Formulas.parameters_with_derivatives [K per unit of the parameter]: "
           "one row per diffusive node, in the model's order, and one column "
           "per derivative_parameter_names entry.\n\n"
           "The network is linearized at the converged temperatures, which "
           "gives the exact tangent of the energy balance, factorized once, and "
           "solved for the change of the balance each parameter makes through "
           "the entities of its parameter formulas: conductive and radiative "
           "couplings, the heat loads (QI, QS, QA, QE, QR) and the temperatures "
           "of boundary nodes. Capacities, and the temperatures of diffusive "
           "nodes (a start value), do not enter a steady state. A coupling that "
           "a callback sets from the temperatures is taken at its converged "
           "value: its own temperature dependence is not in the tangent.\n\n"
           "Raises RuntimeError when the solver is not initialized or the last "
           "solve() did not converge, and ValueError when no derivative "
           "parameter is selected or a selected one enters no parameter "
           "formula.")
      .def_prop_ro("derivative_parameter_names",
                   &SteadyState::derivative_parameter_names,
                   "The parameters of the columns of the last jacobian().")
      // One function for a vector and a matrix of loads: as two overloads
      // their stubs would differ only in the array metadata, which type
      // checkers drop, so the second could never be chosen.
      .def(
          "linear_response",
          [](SteadyState &self,
             const nb::ndarray<const double, nb::device::cpu, nb::c_contig>
                 &heat) -> nb::object {
            if (heat.ndim() != 1 && heat.ndim() != 2) {
              throw nb::value_error(
                  "linear_response: heat has one entry per diffusive node, "
                  "or one column per load case");
            }
            const auto rows = static_cast<Eigen::Index>(heat.shape(0));
            const auto cols = heat.ndim() == 2
                                  ? static_cast<Eigen::Index>(heat.shape(1))
                                  : Eigen::Index{1};
            const Eigen::MatrixXd loads =
                Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                               Eigen::Dynamic, Eigen::RowMajor>>(
                    heat.data(), rows, cols);
            Eigen::MatrixXd response = self.linear_response(loads);
            if (heat.ndim() == 1) {
              return nb::cast(Eigen::VectorXd(response.col(0)));
            }
            return nb::cast(std::move(response));
          },
          "heat"_a, nb::call_guard<LogDrainGuard>(),
          nb::sig("def linear_response(self, heat: "
                  "numpy.typing.NDArray[numpy.float64]) -> "
                  "numpy.typing.NDArray[numpy.float64]"),
          "First-order change of the diffusive temperatures [K] for heat [W] "
          "added to the diffusive nodes, at the temperatures of the last "
          "solve(): a 1-D `heat` and the result have one entry per diffusive "
          "node, in the model's order; a 2-D `heat` gives one column of "
          "temperature changes per column of loads. The same factorization as "
          "jacobian(), one solve per column. Raises as jacobian(), and "
          "ValueError for a length other than the number of diffusive nodes or "
          "an array of more than two dimensions.");
  add_setting_attributes(cls, SolverType::STEADY_STATE);
}

// PeriodicState derives from CrankNicolson here too: every Crank-Nicolson
// setting applies to it, and its periodic options are a settings object of
// their own (PeriodicSettings), copied in and out like Solver.settings.
inline void register_periodic(nb::module_ &m) {
  using pycanha::ThermalMathematicalModel;
  using pycanha::solvers::transient::CrankNicolson;
  using pycanha::solvers::transient::PeriodicMethod;
  using pycanha::solvers::transient::PeriodicReport;
  using pycanha::solvers::transient::PeriodicSettings;
  using pycanha::solvers::transient::PeriodicState;

  nb::enum_<PeriodicMethod> method(m, "PeriodicMethod",
                                   "How PeriodicState chooses the start of the next period.");
  method
      .value("PICARD", PeriodicMethod::PICARD,
             "The end of the last period: plain repetition.")
      .value("ANDERSON", PeriodicMethod::ANDERSON,
             "Anderson acceleration of the repetition.")
      .value("NEWTON_PICARD", PeriodicMethod::NEWTON_PICARD,
             "A Newton step on the change over the last period with the "
             "linearised network. The default.")
      .value("NEWTON_PICARD_ANDERSON", PeriodicMethod::NEWTON_PICARD_ANDERSON,
             "The Newton-Picard step followed by Anderson acceleration: for "
             "models whose controllers make the Newton step alone oscillate.");
  method.def("__str__", [](PeriodicMethod value) {
    return std::string(pycanha::solvers::transient::to_string(value));
  });

  nb::class_<PeriodicSettings>(
      m, "PeriodicSettings",
      "The options of PeriodicState; the time, the iteration of each step and "
      "the storage are its Crank-Nicolson settings.")
      .def(nb::init<>(), "The defaults.")
      .def_rw("method", &PeriodicSettings::method, "PeriodicMethod; NEWTON_PICARD by default.")
      .def_rw("max_periods", &PeriodicSettings::max_periods,
              "Periods run at most, counting the reported one.")
      .def_rw("tolerance", &PeriodicSettings::tolerance,
              "The temperatures at the end of a period differ from those at its "
              "start by at most this, and the estimated distance to the periodic "
              "state is at most this [K].")
      .def_rw("anderson_depth", &PeriodicSettings::anderson_depth,
              "Earlier periods Anderson acceleration combines (ANDERSON and "
              "NEWTON_PICARD_ANDERSON), at least 1.")
      .def_rw("plain_periods", &PeriodicSettings::plain_periods,
              "Periods repeated plainly before the acceleration starts.")
      .def_rw("max_correction", &PeriodicSettings::max_correction,
              "Largest change [K] the acceleration may add to a node's temperature "
              "beyond the end of the period.")
      .def_rw("growth_limit", &PeriodicSettings::growth_limit,
              "A period whose change grows by more than this factor over the "
              "previous one is followed by a plain one and the acceleration "
              "starts again.")
      .def_rw("settling_time_step", &PeriodicSettings::settling_time_step,
              "Time step of the settling periods run before the reported ones [s], "
              "larger than the transient's; 0: the transient's. Settling periods "
              "run when it or mass_scaling is set.")
      .def_rw("mass_scaling", &PeriodicSettings::mass_scaling,
              "After the first settling period, the capacities of the nodes that "
              "carry the slow modes are divided by this until the settling ends; "
              "1: none.")
      .def_rw("slow_multiplier", &PeriodicSettings::slow_multiplier,
              "A mode is slow when plain repetition leaves more than this share of "
              "it after one period.")
      .def_rw("settling_tolerance", &PeriodicSettings::settling_tolerance,
              "Settling stops at a settling period that meets the acceptance tests "
              "with this tolerance [K]...")
      .def_rw("max_settling_periods", &PeriodicSettings::max_settling_periods,
              "... or after this many settling periods.")
      .def("__eq__",
           [](const PeriodicSettings &self, nb::handle other) {
             // Any object may be compared (the stub must match
             // builtins.object.__eq__); anything else compares unequal.
             return nb::isinstance<PeriodicSettings>(other) &&
                    self == nb::cast<const PeriodicSettings &>(other);
           },
           "other"_a)
      .def("__repr__", [](const PeriodicSettings &self) {
        return std::format("PeriodicSettings(method={}, max_periods={}, tolerance={}, "
                           "anderson_depth={}, plain_periods={}, max_correction={}, "
                           "growth_limit={}, settling_time_step={}, mass_scaling={}, "
                           "slow_multiplier={}, settling_tolerance={}, "
                           "max_settling_periods={})",
                           pycanha::solvers::transient::to_string(self.method),
                           self.max_periods, self.tolerance, self.anderson_depth,
                           self.plain_periods, self.max_correction, self.growth_limit,
                           self.settling_time_step, self.mass_scaling,
                           self.slow_multiplier, self.settling_tolerance,
                           self.max_settling_periods);
      });

  nb::class_<PeriodicReport>(m, "PeriodicReport",
                             "What the last PeriodicState.solve() did, period by period.")
      .def_ro("status", &PeriodicReport::status,
              "CONVERGED when the last period met every test, NOT_CONVERGED when "
              "max_periods ran out, FAILED when solve() stopped on an error.")
      .def_ro("method", &PeriodicReport::method, "The method used.")
      .def_ro("periods", &PeriodicReport::periods,
              "Periods run, settling periods and the reported one included.")
      .def_ro("settling_periods", &PeriodicReport::settling_periods,
              "The first settling_periods of them were settling periods.")
      .def_ro("equivalent_periods", &PeriodicReport::equivalent_periods,
              "The periods' time steps over those of a reported period: what the "
              "solve cost in periods at the transient's time step.")
      .def_ro("slow_multipliers", &PeriodicReport::slow_multipliers,
              "With mass_scaling: the multipliers of the slow modes found.")
      .def_ro("scaled_nodes", &PeriodicReport::scaled_nodes,
              "With mass_scaling: the nodes whose capacities were scaled during "
              "settling.")
      .def_ro("settling_time", &PeriodicReport::settling_time,
              "Wall time of the settling periods [s].")
      .def_ro("accelerated_periods", &PeriodicReport::accelerated_periods,
              "Periods started from an accelerated state.")
      .def_ro("restarts", &PeriodicReport::restarts,
              "Times the acceleration started again after a growing change.")
      .def_ro("changes", &PeriodicReport::changes,
              "Per period: the largest change of a diffusive temperature [K].")
      .def_ro("predicted_errors", &PeriodicReport::predicted_errors,
              "Per period: the estimated distance of its end to the periodic state "
              "[K]; NaN without an estimate.")
      .def_ro("load_changes", &PeriodicReport::load_changes,
              "Per period: the largest change of a node load over the period, in "
              "kelvin of the node's own conductance.")
      .def_ro("change_node", &PeriodicReport::change_node,
              "The node with the largest change in the last period.")
      .def_ro("operator_time", &PeriodicReport::operator_time,
              "Time spent building and factorising the linearised operator [s].")
      .def_ro("solve_time", &PeriodicReport::solve_time, "Wall time of solve() [s].")
      .def_prop_ro("converged", &PeriodicReport::converged, "status is CONVERGED.")
      .def_prop_ro("change", &PeriodicReport::change,
                   "The change of the last period [K]; NaN before any.")
      .def_prop_ro("predicted_error", &PeriodicReport::predicted_error,
                   "The estimated distance of the last period's end [K].")
      .def_prop_ro("load_change", &PeriodicReport::load_change,
                   "The load change of the last period [K].")
      .def("to_dict", &PeriodicReport::to_dict, "Flat, as SolverReport.to_dict().")
      .def("__str__", &PeriodicReport::to_string, "The report as text.");

  nb::class_<PeriodicState, CrankNicolson> cls(
      m, "PeriodicState",
      "The periodic state of a model whose loads repeat with a period: the "
      "temperatures that a Crank-Nicolson transient over one period brings back "
      "to themselves.\n\n"
      "The period is the transient's time span, end_time - start_time, one "
      "period of the loads (an orbit). Every other setting is the "
      "Crank-Nicolson one: solve() repeats the transient from start_time, each "
      "time from temperatures chosen by the method (see periodic), until a "
      "period ends where it started. The model then holds the end of that "
      "period, and the output model the period itself.\n\n"
      "A period is accepted when its temperatures change by at most the "
      "tolerance, the distance of its end to the periodic state is estimated at "
      "most the tolerance (a Newton-Picard step with the linearised network), "
      "and each diffusive node's load at its end differs from the load it held "
      "when the period started by at most the tolerance times the node's "
      "conductance (logic that keeps a state of its own between periods, a "
      "thermostat, only shows through the loads it sets). The nodes of each "
      "start whose capacity is negligible for the time step (those without "
      "capacity among them) are first brought to their heat balance: the "
      "Crank-Nicolson steps all but keep any imbalance they start with, "
      "alternating in sign from step to step. A thermostat "
      "that cycles with a period that is not the model's has no periodic state: "
      "solve() then ends NOT_CONVERGED.\n\n"
      "report adds up the transients of every period; periodic_report has the "
      "figures of each period.");
  cls.def(nb::init<std::shared_ptr<ThermalMathematicalModel>>(), "tmm"_a,
          nb::keep_alive<1, 2>(),
          "Create a solver for a model, with unset settings and default periodic "
          "options.")
      .def_prop_rw(
          "periodic",
          [](const PeriodicState &self) -> PeriodicSettings {
            return self.periodic_settings();
          },
          [](PeriodicState &self, const PeriodicSettings &settings) {
            self.set_periodic_settings(settings);
          },
          "The periodic options, a copy: assign a changed PeriodicSettings back. "
          "Raises ValueError for an option out of range.")
      .def_prop_ro(
          "periodic_report",
          [](const PeriodicState &self) -> PeriodicReport { return self.periodic_report(); },
          "What the last solve() did, period by period (a copy).");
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
      "formulas and callbacks may change them during the run; with "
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
          nb::rv_policy::reference_internal, output_model_doc)
      .def_prop_ro("iteration", &CrankNicolson::iteration, iteration_doc);
  add_setting_attributes(cls, SolverType::CRANK_NICOLSON);
  register_periodic(m);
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
      "apply. initialize() raises ValueError when no derivative parameter is "
      "selected.");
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
      .def_prop_ro(
          "iteration", [](const JacobianPropagation &self) { return self.iteration(); },
          iteration_doc)
      .def_prop_ro("parameter_names", &JacobianPropagation::parameter_names,
                   "Parameters the parameter formulas depend on, in first-use order.")
      .def_prop_ro("derivative_parameter_names",
                   &JacobianPropagation::derivative_parameter_names,
                   "Parameters whose derivatives are propagated (the columns of JAC).");
  add_setting_attributes(cls, SolverType::JACOBIAN_PROPAGATION);
}

} // namespace pycanha::bindings::solvers
