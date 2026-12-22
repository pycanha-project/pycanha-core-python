#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include "pycanha-core/parameters/formulas.hpp"

namespace nb = nanobind;

// Python functions as the functions of callable formulas, and what the
// garbage collector needs to see of them.
//
// A collection of formulas holds its Python functions inside C++ objects, so
// the collector cannot see those references: a function that refers back to
// its model (a bound method of an object that holds the model, say) would
// make a cycle that is never collected. The GC hooks of the Python object
// that owns the collection visit and release them. Exactly one Python object
// does, whatever the number of wrappers of the collection or of its model,
// because visiting a reference twice would make the collector free objects
// that are still in use:
// - a Formulas created from Python: its own Python object;
// - the Formulas a model created: the Python object of the model when Python
//   owns it, else the Python object of the ThermalModel that created both.
namespace pycanha::bindings::parameters {

class PythonFormulaFunction;

// The functions of each collection, as they are created and destroyed, so
// that the GC hooks reach them without building every formula. Never
// destroyed: a function may be destroyed after the module's static objects.
using PythonFunctionsByCollection =
    std::unordered_map<const pycanha::Formulas *,
                       std::unordered_set<const PythonFormulaFunction *>>;
inline PythonFunctionsByCollection &python_functions() {
  static auto *functions = new PythonFunctionsByCollection();
  return *functions;
}

// The function of a callable formula: a Python callable that takes no
// arguments and returns a float. Each copy holds its own reference, as
// nanobind's std::function caster does. A copy stored in a collection
// (`owner`) is listed for that collection while it exists. Every operation
// holds the GIL, which also guards the list.
class PythonFormulaFunction {
public:
  PythonFormulaFunction(nb::handle function, const pycanha::Formulas *owner,
                        std::string target)
      : _function(function.ptr()), _owner(owner), _target(std::move(target)) {
    nb::gil_scoped_acquire gil;
    Py_XINCREF(_function);
    enlist();
  }
  PythonFormulaFunction(const PythonFormulaFunction &other)
      : _owner(other._owner), _target(other._target) {
    nb::gil_scoped_acquire gil;
    _function = other._function;
    Py_XINCREF(_function);
    enlist();
  }
  PythonFormulaFunction(PythonFormulaFunction &&other)
      : _owner(other._owner), _target(std::move(other._target)) {
    nb::gil_scoped_acquire gil;
    _function = std::exchange(other._function, nullptr);
    enlist();
  }
  PythonFormulaFunction &operator=(const PythonFormulaFunction &) = delete;
  PythonFormulaFunction &operator=(PythonFormulaFunction &&) = delete;
  ~PythonFormulaFunction() {
    nb::gil_scoped_acquire gil;
    delist();
    Py_XDECREF(std::exchange(_function, nullptr));
  }

  double operator()() const {
    nb::gil_scoped_acquire gil;
    if (_function == nullptr) {
      throw std::runtime_error("The Python function of the formula of " + _target +
                               " was released when its model was collected.");
    }
    const nb::object result = nb::handle(_function)();
    double value = 0.0;
    if (!nb::try_cast<double>(result, value)) {
      const std::string type = nb::cast<std::string>(result.type().attr("__name__"));
      throw nb::type_error(("The function of the formula of " + _target + " returned " +
                            type + " where a float was expected.")
                               .c_str());
    }
    return value;
  }

  [[nodiscard]] PyObject *function() const noexcept { return _function; }
  [[nodiscard]] const std::string &target() const noexcept { return _target; }

  // Drops the reference (a GC hook clearing a cycle); applying the formula
  // then raises.
  void release() const noexcept {
    nb::gil_scoped_acquire gil;
    Py_XDECREF(std::exchange(_function, nullptr));
  }

private:
  void enlist() {
    if (_owner != nullptr) {
      python_functions()[_owner].insert(this);
    }
  }
  void delist() noexcept {
    if (_owner == nullptr) {
      return;
    }
    auto &functions = python_functions();
    if (const auto found = functions.find(_owner); found != functions.end()) {
      found->second.erase(this);
      if (found->second.empty()) {
        functions.erase(found);
      }
    }
  }

  // Mutable so that a GC hook can release it through the const function a
  // CallableFormula exposes.
  mutable PyObject *_function{nullptr};
  const pycanha::Formulas *_owner{nullptr};
  std::string _target;
};

// Calls `visit` with every Python function `formulas` holds, once each.
template <typename Visit>
int for_each_python_function(const pycanha::Formulas &formulas, Visit &&visit) {
  const auto found = python_functions().find(&formulas);
  if (found == python_functions().end()) {
    return 0;
  }
  for (const PythonFormulaFunction *function : found->second) {
    if (function->function() != nullptr) {
      if (const int result = visit(function->function()); result != 0) {
        return result;
      }
    }
  }
  return 0;
}

inline void release_python_functions(const pycanha::Formulas &formulas) {
  const auto found = python_functions().find(&formulas);
  if (found == python_functions().end()) {
    return;
  }
  for (const PythonFormulaFunction *function : found->second) {
    function->release();
  }
}

// Whether a shared_ptr was made by nanobind from a Python object, so that it
// holds a reference to that object (which then owns the C++ object).
template <typename T> bool held_from_python(const std::shared_ptr<T> &pointer) noexcept {
  return std::get_deleter<nb::detail::py_deleter>(pointer) != nullptr;
}

// Whether the Python object `self` owns the C++ object it wraps (it was
// created from Python), rather than refers to one another object owns.
inline bool owns_its_object(PyObject *self) noexcept { return nb::inst_state(self).second; }

// GC hooks of Formulas: they visit and release the functions of a collection
// created from Python.
inline int formulas_tp_traverse(PyObject *self, visitproc visit, void *arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self) || !owns_its_object(self)) {
    return 0;
  }
  return for_each_python_function(*nb::inst_ptr<pycanha::Formulas>(self),
                                   [visit, arg](PyObject *function) {
                                     Py_VISIT(function);
                                     return 0;
                                   });
}

inline int formulas_tp_clear(PyObject *self) {
  if (nb::inst_ready(self) && owns_its_object(self)) {
    release_python_functions(*nb::inst_ptr<pycanha::Formulas>(self));
  }
  return 0;
}

inline PyType_Slot formulas_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void *>(formulas_tp_traverse)},
    {Py_tp_clear, reinterpret_cast<void *>(formulas_tp_clear)},
    {0, nullptr}};

} // namespace pycanha::bindings::parameters
