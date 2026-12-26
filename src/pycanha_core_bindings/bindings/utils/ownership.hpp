#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

namespace nb = nanobind;

namespace pycanha::bindings::utils {

// A model stores Python functions in its C++ objects, and Python hands out the
// parts of a model as objects of their own: tm.tmm, tm.callbacks, tmm.formulas.
// To free the cycles they make, Python's garbage collector asks each object
// what it holds (tp_traverse), and frees a group of objects that only the
// group itself holds. Two rules follow:
//
// - What a C++ object holds is reported once, by the Python object that owns
//   it. Reported by another one, it is freed while still in use.
// - The Python object of a part holds the owner of the part, and reports that.
//
// A reference that nobody reports only keeps memory.

// Python objects, found by the address of a C++ object that is theirs. An
// entry lasts as long as its Python object, which it does not keep alive.
class ObjectsByAddress {
public:
  void add(nb::handle object, std::initializer_list<const void *> addresses) {
    for (const void *address : addresses) {
      _objects.insert_or_assign(address, object.ptr());
    }
    nb::keep_alive_cb(object, new Entries{this, object.ptr(), addresses},
                      [](void *payload) noexcept {
                        const std::unique_ptr<Entries> entries(static_cast<Entries *>(payload));
                        entries->map->remove(*entries);
                      });
  }

  // The object, or nullptr.
  [[nodiscard]] PyObject *find(const void *address) const {
    const auto found = _objects.find(address);
    return found != _objects.end() ? found->second : nullptr;
  }

private:
  struct Entries {
    ObjectsByAddress *map;
    PyObject *object;
    std::vector<const void *> addresses;
  };

  void remove(const Entries &entries) {
    for (const void *address : entries.addresses) {
      // The address may already belong to an object made since.
      if (const auto found = _objects.find(address);
          found != _objects.end() && found->second == entries.object) {
        _objects.erase(found);
      }
    }
  }

  std::unordered_map<const void *, PyObject *> _objects;
};

// The owner of each part made in C++. A model that C++ made for Python, a
// copy, owns itself.
inline ObjectsByAddress &owners() {
  static ObjectsByAddress map;
  return map;
}

// The ThermalModel of each ThermalMathematicalModel, made by it or given to it.
inline ObjectsByAddress &thermal_models() {
  static ObjectsByAddress map;
  return map;
}

// Whether `self` owns the C++ object at `address`, the one it stands for.
[[nodiscard]] inline bool owns(PyObject *self, const void *address) {
  return nb::inst_state(self).second || owners().find(address) == self;
}

// The Python object a shared pointer holds, or nullptr when it holds a C++
// object that has none.
template <typename T>
[[nodiscard]] PyObject *python_object_of(const std::shared_ptr<T> &pointer) noexcept {
  const auto *deleter = std::get_deleter<nb::detail::py_deleter>(pointer);
  return deleter != nullptr ? deleter->o : nullptr;
}

// The tp_traverse of a class whose objects stand for a T that may be a part:
// `visit_contents` reports what a T holds.
template <typename T, int (*visit_contents)(T &, visitproc, void *)>
int traverse(PyObject *self, visitproc visit, void *arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) {
    return 0;
  }
  T *object = nb::inst_ptr<T>(self);
  if (owns(self, object)) {
    return visit_contents(*object, visit, arg);
  }
  Py_VISIT(owners().find(object));
  return 0;
}

// The tp_clear that goes with it: `clear_contents` drops what a T holds.
template <typename T, void (*clear_contents)(T &)> int clear(PyObject *self) {
  if (nb::inst_ready(self)) {
    if (T *object = nb::inst_ptr<T>(self); owns(self, object)) {
      clear_contents(*object);
    }
  }
  return 0;
}

// Call policy of a getter that returns a part by reference: its Python object
// keeps the owner of the part alive, whatever object it was asked from.
template <typename Part> struct KeepOwner {
  static void precall(PyObject ** /*args*/, std::size_t /*nargs*/,
                      nb::detail::cleanup_list * /*cleanup*/) {}
  template <std::size_t N>
  static void postcall(PyObject ** /*args*/, std::integral_constant<std::size_t, N> /*nargs*/,
                       nb::handle result) {
    PyObject *owner = owners().find(nb::inst_ptr<Part>(result));
    if (owner != nullptr && owner != result.ptr()) {
      nb::keep_alive_obj(result, owner);
    }
  }
};

// Call policy that runs `record` on the object a constructor made.
template <void (*record)(nb::handle)> struct RecordSelf {
  static void precall(PyObject ** /*args*/, std::size_t /*nargs*/,
                      nb::detail::cleanup_list * /*cleanup*/) {}
  template <std::size_t N>
  static void postcall(PyObject **args, std::integral_constant<std::size_t, N> /*nargs*/,
                       nb::handle /*result*/) {
    record(args[0]);
  }
};

// Call policy that runs `record` on the copy a function returns, alone or as
// the first item of a tuple.
template <void (*record)(nb::handle)> struct RecordCopy {
  static void precall(PyObject ** /*args*/, std::size_t /*nargs*/,
                      nb::detail::cleanup_list * /*cleanup*/) {}
  template <std::size_t N>
  static void postcall(PyObject ** /*args*/, std::integral_constant<std::size_t, N> /*nargs*/,
                       nb::handle result) {
    record(nb::isinstance<nb::tuple>(result) ? nb::handle(nb::borrow<nb::tuple>(result)[0])
                                             : result);
  }
};

} // namespace pycanha::bindings::utils
