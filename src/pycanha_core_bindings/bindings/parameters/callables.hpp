#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "bindings/utils/ownership.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"

namespace nb = nanobind;

namespace pycanha::bindings::parameters {

// A Python function held by a callable formula. The formula's std::function
// and its copies (a clone, a formula added by copy) share one of these, so
// the function has one strong reference whatever the number of formulas.
class StoredFunction {
public:
  // `target` is the formula's, for the error messages.
  StoredFunction(nb::callable function, std::string target)
      : _function(std::move(function)), _target(std::move(target)) {}
  StoredFunction(const StoredFunction &) = delete;
  StoredFunction &operator=(const StoredFunction &) = delete;
  StoredFunction(StoredFunction &&) = delete;
  StoredFunction &operator=(StoredFunction &&) = delete;
  ~StoredFunction() {
    if (_function.is_valid()) {
      const nb::gil_scoped_acquire gil;
      _function.reset();
    }
  }

  [[nodiscard]] nb::handle get() const { return _function; }
  [[nodiscard]] const std::string &target() const { return _target; }
  // For the garbage collector: drops the function of a formula that is about
  // to be destroyed with its model.
  void clear() { _function.reset(); }

private:
  nb::object _function;
  std::string _target;
};

// What a CallableFormula of the bindings runs.
struct FunctionCall {
  std::shared_ptr<StoredFunction> stored;

  double operator()() const {
    const nb::gil_scoped_acquire gil;
    if (!stored->get().is_valid()) {
      throw std::runtime_error("The function of this formula was already released");
    }
    const nb::object result = stored->get()();
    double value = 0.0;
    if (!nb::try_cast<double>(result, value)) {
      const std::string message = "The function of the formula of " + stored->target() +
                                  " returned " + nb::type_name(result.type()).c_str() +
                                  " where a float was expected";
      throw nb::type_error(message.c_str());
    }
    return value;
  }
};

// The Python function of a callable formula, or nullptr when it runs
// something else.
[[nodiscard]] inline const FunctionCall *
function_call_of(const pycanha::CallableFormula &formula) {
  return formula.function().target<FunctionCall>();
}

// The Python functions held by the callable formulas of each collection. The
// garbage collector must see them, and asking the collection for its formulas
// would build an object for every one of them at each collection.
class HeldFunctions {
public:
  static HeldFunctions &instance() {
    static HeldFunctions held;
    return held;
  }

  void add(const pycanha::Formulas &formulas,
           const std::shared_ptr<StoredFunction> &stored) {
    auto &functions = _functions[&formulas];
    // Forget the functions of removed formulas once they are half of the list.
    if (functions.size() >= 2 * _live[&formulas] + 8) {
      std::erase_if(functions, [](const auto &function) { return function.expired(); });
      _live[&formulas] = functions.size();
    }
    functions.push_back(stored);
  }

  // The functions that only a formula of `formulas` holds. One that a clone
  // or a formula made in Python shares has another owner, which the garbage
  // collector must take for an outside reference.
  [[nodiscard]] std::vector<StoredFunction *> of(const pycanha::Formulas &formulas) const {
    std::vector<StoredFunction *> owned;
    const auto found = _functions.find(&formulas);
    if (found == _functions.end()) {
      return owned;
    }
    for (const auto &function : found->second) {
      if (function.use_count() == 1) {
        owned.push_back(function.lock().get());
      }
    }
    return owned;
  }

private:
  std::unordered_map<const pycanha::Formulas *, std::vector<std::weak_ptr<StoredFunction>>>
      _functions;
  std::unordered_map<const pycanha::Formulas *, std::size_t> _live;
};

// Report and release the functions `formulas` holds.
inline int visit_functions(pycanha::Formulas &formulas, visitproc visit, void *arg) {
  for (const StoredFunction *stored : HeldFunctions::instance().of(formulas)) {
    Py_VISIT(stored->get().ptr());
  }
  return 0;
}

inline void clear_functions(pycanha::Formulas &formulas) {
  for (StoredFunction *stored : HeldFunctions::instance().of(formulas)) {
    stored->clear();
  }
}

inline PyType_Slot formulas_gc_slots[] = {
    {Py_tp_traverse,
     reinterpret_cast<void *>(utils::traverse<pycanha::Formulas, visit_functions>)},
    {Py_tp_clear, reinterpret_cast<void *>(utils::clear<pycanha::Formulas, clear_functions>)},
    {0, nullptr}};

} // namespace pycanha::bindings::parameters
