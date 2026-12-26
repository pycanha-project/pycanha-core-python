#pragma once

#include <deque>
#include <string>
#include <utility>

namespace pycanha::bindings::utils {

// nanobind keeps the docstring pointers it is given, so a docstring assembled
// at registration needs storage that outlives the module. A deque never moves
// its elements, so the pointers stay valid as more are added.
inline const char *stored_doc(std::string text) {
  static std::deque<std::string> docs;
  return docs.emplace_back(std::move(text)).c_str();
}

} // namespace pycanha::bindings::utils
