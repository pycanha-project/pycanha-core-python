#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/trampoline.h>

#include "bindings/tmm/bulk.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace nb = nanobind;
using nanobind::literals::operator""_a;

namespace pycanha::bindings::solvers {

// Passes the functions of a retracer written in Python on to the Python class.
class PyRetracer : public pycanha::solvers::Retracer {
public:
  NB_TRAMPOLINE(pycanha::solvers::Retracer);

  // The solver may ask at any time and cannot take an exception here: one goes
  // to sys.unraisablehook and counts as not initialized.
  [[nodiscard]] bool is_initialized() const noexcept override {
    try {
      NB_OVERRIDE_PURE(is_initialized);
    } catch (nb::python_error &error) {
      const nb::gil_scoped_acquire gil;
      error.discard_as_unraisable("Retracer.is_initialized()");
    } catch (const std::exception &error) {
      const nb::gil_scoped_acquire gil;
      PyErr_SetString(PyExc_RuntimeError, error.what());
      PyErr_WriteUnraisable(nb_trampoline.base().ptr());
    }
    return false;
  }

  void begin_solve() override { NB_OVERRIDE_PURE(begin_solve); }
  void update() override { NB_OVERRIDE_PURE(update); }

  [[nodiscard]] bool accepts_convergence(double tolerance) const override {
    NB_OVERRIDE_PURE(accepts_convergence, tolerance);
  }

  // The solver reads the load through a span, so what Python returned is kept
  // here until the next call.
  [[nodiscard]] std::span<const double> internal_load() const override {
    const nb::gil_scoped_acquire gil;
    const nb::object result = call("internal_load");
    std::span<const double> load;
    if (nb::ndarray_check(result)) {
      _load_array = nb::cast<tmm::DoubleArray>(result);
      load = tmm::span_of(*_load_array);
    } else {
      _load_array.reset();
      _load_list = nb::cast<std::vector<double>>(result);
      load = _load_list;
    }
    if (!load.empty() && (_model != nullptr)) {
      const Index num_nodes = _model->nodes().get_num_nodes();
      if (!std::cmp_equal(load.size(), num_nodes)) {
        throw nb::value_error((class_name() + ".internal_load() returned " +
                               std::to_string(load.size()) +
                               " values; the solver takes one per node (" +
                               std::to_string(num_nodes) + ") or none")
                                  .c_str());
      }
    }
    return load;
  }

  [[nodiscard]] const SparseMatrix &overflow() const override {
    const nb::gil_scoped_acquire gil;
    _overflow = nb::cast<SparseMatrix>(call("overflow"));
    const bool empty = (_overflow.rows() == 0) && (_overflow.cols() == 0);
    if (!empty && (_model != nullptr)) {
      const Index num_nodes = _model->nodes().get_num_nodes();
      if ((_overflow.rows() != num_nodes) || (_overflow.cols() != num_nodes)) {
        throw nb::value_error((class_name() + ".overflow() returned a " +
                               std::to_string(_overflow.rows()) + " x " +
                               std::to_string(_overflow.cols()) +
                               " matrix; the solver takes one row and column per node (" +
                               std::to_string(num_nodes) + ") or a 0 x 0 matrix")
                                  .c_str());
      }
    }
    return _overflow;
  }

  [[nodiscard]] pycanha::solvers::RetracerCounters counters() const override {
    NB_OVERRIDE_PURE(counters);
  }

  bool end_solve() override { NB_OVERRIDE_PURE(end_solve); }

private:
  friend class RetracerModelScope;

  [[nodiscard]] nb::object call(const char *name) const {
    const nb::handle self = nb_trampoline.base();
    const nb::handle type = self.type();
    if (type.attr(name).is(nb::type<pycanha::solvers::Retracer>().attr(name))) {
      throw nb::type_error((class_name() + " does not define " + name + "()").c_str());
    }
    return self.attr(name)();
  }
  [[nodiscard]] std::string class_name() const {
    return nb::cast<std::string>(nb_trampoline.base().type().attr("__name__"));
  }

  // The model of the running solve.
  const pycanha::ThermalMathematicalModel *_model{nullptr};
  mutable std::optional<tmm::DoubleArray> _load_array;
  mutable std::vector<double> _load_list;
  mutable SparseMatrix _overflow;
};

// Tells a retracer written in Python which model the running solve works on,
// to check the size of what it returns.
class RetracerModelScope {
public:
  explicit RetracerModelScope(pycanha::solvers::Solver &solver)
      : _retracer(std::dynamic_pointer_cast<PyRetracer>(solver.retracer())) {
    if (_retracer != nullptr) {
      _previous = _retracer->_model;
      _retracer->_model = (solver.*&ModelAccess::_tmm_shptr).get();
    }
  }
  ~RetracerModelScope() {
    if (_retracer != nullptr) {
      _retracer->_model = _previous;
    }
  }
  RetracerModelScope(const RetracerModelScope &) = delete;
  RetracerModelScope &operator=(const RetracerModelScope &) = delete;
  RetracerModelScope(RetracerModelScope &&) = delete;
  RetracerModelScope &operator=(RetracerModelScope &&) = delete;

private:
  // The solver's model is a protected member with no getter.
  struct ModelAccess : pycanha::solvers::Solver {
    using Solver::_tmm_shptr;
  };

  std::shared_ptr<PyRetracer> _retracer;
  const pycanha::ThermalMathematicalModel *_previous{nullptr};
};

// The retracer a caller hands to a solver. A Python object whose class forgot
// super().__init__() holds no C++ retracer, and nanobind's own message for it
// lists the accepted types only.
inline std::shared_ptr<pycanha::solvers::Retracer> retracer_from(nb::handle object) {
  if (nb::isinstance<pycanha::solvers::Retracer>(object) && !nb::inst_ready(object)) {
    const auto name = nb::cast<std::string>(object.type().attr("__name__"));
    throw nb::type_error(
        (name + ".__init__() must call super().__init__()").c_str());
  }
  return nb::cast<std::shared_ptr<pycanha::solvers::Retracer>>(object);
}

inline void register_retracer(nb::module_ &m) {
  using pycanha::solvers::Retracer;
  using pycanha::solvers::RetracerCounters;

  nb::class_<RetracerCounters>(m, "RetracerCounters",
                               "What a Retracer did during the last solve, copied "
                               "into the SolverReport.")
      .def(
          "__init__",
          [](RetracerCounters *self, int retraces, std::int64_t overflow_couplings,
             double overflow_share) {
            new (self) RetracerCounters{.retraces = retraces,
                                        .overflow_couplings = overflow_couplings,
                                        .overflow_share = overflow_share};
          },
          "retraces"_a = 0, "overflow_couplings"_a = 0, "overflow_share"_a = 0.0,
          "Create the counters.")
      .def_rw("retraces", &RetracerCounters::retraces, "Traces made since begin_solve().")
      .def_rw("overflow_couplings", &RetracerCounters::overflow_couplings,
              "Couplings of the last trace with no slot in the model's radiative "
              "matrices, carried as the internal load.")
      .def_rw("overflow_share", &RetracerCounters::overflow_share,
              "Sum of those couplings over the sum of every coupling of the last "
              "trace [m^2/m^2].");

  nb::class_<Retracer, PyRetracer>(
      m, "Retracer",
      "Radiative couplings that are recomputed during a solve.\n\n"
      "A solver with a retracer (Solver.set_retracer) calls it at fixed points: "
      "begin_solve() before its iteration loop, update() right before every "
      "model callback, accepts_convergence() right after every linear solve and "
      "end_solve() after the loop. The order at a callback is therefore "
      "retracer, formulas, user callbacks: a formula on a radiative coupling "
      "the retracer also writes wins.\n\n"
      "The retracer writes the couplings that are stored in the model as plain "
      "values (set_coupling_value, set_values) and never inserts one during a "
      "solve. The couplings that are not stored (the overflow) enter as an "
      "internal load, added to the node loads, and as overflow() in the "
      "radiative coupling output.\n\n"
      "A Python class can derive from it. It must call super().__init__() and "
      "define the eight functions; an exception in one of them reaches the "
      "caller of solve(), except in is_initialized().\n\n"
      "One that refers to its solver, or to the ThermalModel whose solver it is "
      "set on, keeps both in memory: Python cannot free them. Call "
      "set_retracer(None) when it is no longer needed.")
      .def(nb::init<>(), "To be called by the __init__ of a derived class.")
      .def("is_initialized", &Retracer::is_initialized,
           "Whether begin_solve() can run on the model as it is now, without "
           "another initialization of the retracer. Part of the solver's "
           "is_initialized(). An exception raised here goes to "
           "sys.unraisablehook and counts as False.")
      .def("begin_solve", &Retracer::begin_solve,
           "Called before the iteration loop: trace again when the temperatures "
           "moved since the last trace, write the couplings and compute the "
           "internal load. Raise when the model no longer matches the retracer.")
      .def("update", &Retracer::update,
           "Called before every model callback: trace again when due and "
           "recompute the internal load at the current temperatures.")
      .def("accepts_convergence", &Retracer::accepts_convergence, "tolerance"_a,
           "Called right after a linear solve, once the solver's own test "
           "passed: whether the temperatures are close enough to those of the "
           "latest trace to accept convergence. `tolerance` [K] is the "
           "solver's.")
      .def(
          "internal_load",
          [](const Retracer &self) {
            const std::span<const double> load = self.internal_load();
            return tmm::to_numpy(std::vector<double>(load.begin(), load.end()));
          },
          "One value per node [W], in the model's internal node order; empty "
          "when there is no overflow.")
      .def(
          "overflow",
          [](const Retracer &self) -> Retracer::SparseMatrix { return self.overflow(); },
          "The overflow couplings [m^2]: a scipy.sparse.csr_matrix, upper "
          "triangle by internal node index (diffusive nodes first), one row and "
          "column per node; 0 x 0 when there is none.")
      .def("counters", &Retracer::counters, "The RetracerCounters of the last solve.")
      .def("end_solve", &Retracer::end_solve,
           "Called after the iteration loop. True when it changed which "
           "couplings the model stores, after which the solver deinitializes "
           "itself.");
}

} // namespace pycanha::bindings::solvers
