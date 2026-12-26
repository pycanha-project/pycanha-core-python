#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace pycanha::bindings::utils {

// Runs `read`, a reader of the core, on a .TMD file. HDF5 reports a file it
// cannot read with exceptions that are no std::exception: Python would get a
// SystemError that says nothing.
template <typename Read> auto read_tmd_file(const std::string &filepath, const Read &read) {
  try {
    return read();
  } catch (const std::exception &) {
    throw;
  } catch (...) {
    throw std::runtime_error("Cannot read '" + filepath +
                             "': it is not a .TMD file, or part of the expected data is missing");
  }
}

} // namespace pycanha::bindings::utils
