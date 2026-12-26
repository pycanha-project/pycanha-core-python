#pragma once

#include <Eigen/Core>

namespace pycanha::bindings::utils {

// A const matrix as nanobind has to be given it to make a numpy view that
// Python cannot write to: from the matrix itself it makes one that it can.
template <typename Matrix>
[[nodiscard]] Eigen::Map<const Matrix> read_only(const Matrix &matrix) {
  return {matrix.data(), matrix.rows(), matrix.cols()};
}

} // namespace pycanha::bindings::utils
