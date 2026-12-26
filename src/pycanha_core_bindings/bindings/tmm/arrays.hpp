#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

namespace pycanha::bindings::tmm {

// Arrays read in place: a C-contiguous 1-D array of the exact dtype passes
// without a copy; anything else is converted once by nanobind.
template <typename T>
using InArray = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using DoubleArray = InArray<double>;
using OptionalDoubleArray = std::optional<DoubleArray>;

template <typename T> [[nodiscard]] std::span<const T> span_of(const InArray<T> &array) {
  return {array.data(), array.shape(0)};
}

[[nodiscard]] inline std::span<const double> span_of(const OptionalDoubleArray &array) {
  return array.has_value() ? span_of(*array) : std::span<const double>{};
}

// A numpy array that owns `values`.
template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T> values) {
  auto *owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void *pointer) noexcept {
    delete static_cast<std::vector<T> *>(pointer);
  });
  const std::size_t shape[1] = {owned->size()};
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(owned->data(), 1, shape, owner);
}

// A read-only numpy view of values that live as long as the Python object
// `owner`.
template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, const T, nb::ndim<1>> view_of(std::span<const T> values,
                                                                    nb::handle owner) {
  const std::size_t shape[1] = {values.size()};
  return nb::ndarray<nb::numpy, const T, nb::ndim<1>>(values.data(), 1, shape, owner);
}

template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, const T, nb::ndim<1>> view_of(const std::vector<T> &values,
                                                                    nb::handle owner) {
  return view_of(std::span<const T>(values), owner);
}

} // namespace pycanha::bindings::tmm
