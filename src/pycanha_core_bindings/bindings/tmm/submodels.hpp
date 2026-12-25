#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings/tmm/arrays.hpp"
#include "bindings/utils/ownership.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace nb = nanobind;
using nanobind::literals::operator""_a;

// A submodel id is a plain int in Python. An int that does not fit an id is no
// match for the argument (TypeError).
template <> struct nanobind::detail::type_caster<pycanha::SubmodelId> {
  NB_TYPE_CASTER(pycanha::SubmodelId, const_name("int"))

  bool from_python(handle source, uint8_t flags, cleanup_list *cleanup) noexcept {
    make_caster<std::uint16_t> caster;
    if (!caster.from_python(source, flags, cleanup)) {
      return false;
    }
    value = static_cast<pycanha::SubmodelId>(caster.value);
    return true;
  }
  static handle from_cpp(pycanha::SubmodelId id, rv_policy policy,
                         cleanup_list *cleanup) noexcept {
    return make_caster<std::uint16_t>::from_cpp(std::to_underlying(id), policy, cleanup);
  }
};

namespace pycanha::bindings::tmm {

using pycanha::SubmodelId;

// The `submodel` argument of a bulk call: one id for every entry, or an array
// with one per entry. The int64 form comes before the uint16 one: when no form
// matches the dtype exactly, the first one takes the converted array, and only
// a conversion to int64 cannot wrap an id.
using SubmodelArg = std::variant<SubmodelId, InArray<std::int64_t>, InArray<std::uint16_t>>;

// A SubmodelArg read as the core takes it.
class SubmodelIds {
public:
  explicit SubmodelIds(const SubmodelArg &ids) {
    if (const auto *scalar = std::get_if<SubmodelId>(&ids)) {
      _scalar = *scalar;
    } else if (const auto *wide = std::get_if<InArray<std::int64_t>>(&ids)) {
      _ids.emplace();
      _ids->reserve(wide->shape(0));
      for (const std::int64_t id : span_of(*wide)) {
        if (!std::in_range<std::uint16_t>(id)) {
          throw std::invalid_argument("submodel id " + std::to_string(id) +
                                      " is outside 0 .. " +
                                      std::to_string(pycanha::MAX_SUBMODEL_ID));
        }
        _ids->push_back(static_cast<SubmodelId>(id));
      }
    } else {
      const auto narrow = span_of(std::get<InArray<std::uint16_t>>(ids));
      _ids.emplace();
      _ids->reserve(narrow.size());
      for (const std::uint16_t id : narrow) {
        _ids->push_back(static_cast<SubmodelId>(id));
      }
    }
  }

  [[nodiscard]] bool is_scalar() const { return !_ids.has_value(); }
  [[nodiscard]] SubmodelId scalar() const { return _scalar; }
  // One id per entry; a single id is repeated for `count` entries.
  [[nodiscard]] std::span<const SubmodelId> array(std::size_t count) {
    if (is_scalar()) {
      _ids.emplace(count, _scalar);
    }
    return *_ids;
  }

private:
  SubmodelId _scalar{pycanha::ROOT_SUBMODEL};
  std::optional<std::vector<SubmodelId>> _ids;
};

// call() for ROOT, which the core looks up faster than a submodel; else
// call(id), or call(ids) with one per entry.
template <typename Call> auto with_submodels(const SubmodelArg &submodel, const Call &call) {
  SubmodelIds ids(submodel);
  if (!ids.is_scalar()) {
    return call(ids.array(0));
  }
  return ids.scalar() == pycanha::ROOT_SUBMODEL ? call() : call(ids.scalar());
}

// call(id_1, id_2), or call(ids_1, ids_2) with one per entry when either is an
// array.
template <typename Call>
auto with_submodels(const SubmodelArg &submodel_1, const SubmodelArg &submodel_2,
                    std::size_t count, const Call &call) {
  SubmodelIds ids_1(submodel_1);
  SubmodelIds ids_2(submodel_2);
  return ids_1.is_scalar() && ids_2.is_scalar()
             ? call(ids_1.scalar(), ids_2.scalar())
             : call(ids_1.array(count), ids_2.array(count));
}

// Ids as a uint16 numpy array.
[[nodiscard]] inline nb::ndarray<nb::numpy, std::uint16_t, nb::ndim<1>>
ids_to_numpy(std::span<const SubmodelId> ids) {
  std::vector<std::uint16_t> values;
  values.reserve(ids.size());
  for (const SubmodelId id : ids) {
    values.push_back(std::to_underlying(id));
  }
  return to_numpy(std::move(values));
}

inline void register_submodels(nb::module_ &m) {
  m.attr("MAX_NODE_NUM") = pycanha::MAX_NODE_NUM;
  m.attr("MIN_NODE_NUM") = pycanha::MIN_NODE_NUM;
  m.attr("MAX_NUM_NODES") = pycanha::MAX_NUM_NODES;
  m.attr("ROOT_SUBMODEL") = std::to_underlying(pycanha::ROOT_SUBMODEL);
  m.attr("MAX_SUBMODEL_ID") = pycanha::MAX_SUBMODEL_ID;

  m.def("is_valid_node_num", &pycanha::is_valid_node_num, "node_num"_a,
        "Whether a number can be the number of a node: MIN_NODE_NUM <= n <= "
        "MAX_NODE_NUM, which is -2**47 < n < 2**47.");

  // The namespace node_key of the core, as functions with its name in front.
  namespace key = pycanha::node_key;
  m.attr("node_key_number_bits") = key::number_bits;
  m.attr("node_key_submodel_base") = key::submodel_base;
  m.attr("node_key_number_bias") = key::number_bias;
  m.def("node_key_make", &key::make, "number"_a, "submodel"_a,
        "The key that identifies a node in the whole model: the number itself "
        "in ROOT, submodel * 2**48 + number + 2**47 in a submodel. Sorting by "
        "key gives the ROOT nodes first and then each submodel, each by "
        "number.");
  m.def("node_key_in_submodel", &key::in_submodel, "key"_a,
        "Whether a node key belongs to a submodel other than ROOT.");
  m.def("node_key_submodel", &key::submodel, "key"_a, "The submodel of a node key.");
  m.def("node_key_number", &key::number, "key"_a, "The node number of a node key.");
  m.def("node_key_range", &key::range, "submodel"_a,
        "The first key of a submodel and one past its last.");

  using pycanha::SubmodelRegistry;
  nb::class_<SubmodelRegistry>(
      m, "SubmodelRegistry",
      "Names and ids of submodels.\n\n"
      "Names are case-insensitive and stored in lower case; they start with a "
      "letter and hold only letters, digits and \"_\". \"root\" is ROOT's, "
      "which cannot be renamed or removed. Ids are given in creation order and "
      "never reused.")
      .def(nb::init<>(), "A registry with ROOT only.")
      .def("add", &SubmodelRegistry::add, "name"_a,
           "Add a submodel and return its id. ValueError for an invalid or "
           "taken name.")
      .def("rename", &SubmodelRegistry::rename, "id"_a, "name"_a, "Rename a submodel.")
      .def("remove", &SubmodelRegistry::remove, "id"_a, "Forget a submodel.")
      .def("find", &SubmodelRegistry::find, "name"_a,
           "The id of a name, in any case, or None.")
      .def("contains", &SubmodelRegistry::contains, "id"_a,
           "Whether an id names an existing submodel, ROOT included.")
      .def("name", [](const SubmodelRegistry &self, SubmodelId id) { return self.name(id); },
           "id"_a, "The stored name. ValueError for an unknown id.")
      .def("ids", &SubmodelRegistry::ids, "The existing submodels, ROOT first, then by id.")
      .def("size", &SubmodelRegistry::size, "Number of existing submodels, ROOT included.")
      .def("id_bound", &SubmodelRegistry::id_bound,
           "One past the largest id ever given: the size a table indexed by id "
           "needs.")
      .def_static("normalize", &SubmodelRegistry::normalize, "name"_a,
                  "The stored form of a name, or None when it is not valid.");

  using pycanha::FlattenMapping;
  nb::class_<FlattenMapping>(
      m, "FlattenMapping",
      "What flattening a model did: for every node it moved to ROOT, the "
      "number it got there and the node key it had before (see "
      "node_key_make), sorted by number. unflatten() takes it to move those "
      "nodes back.")
      .def(
          "__init__",
          [](FlattenMapping *self, const InArray<NodeNum> &numbers,
             const InArray<pycanha::NodeKey> &keys) {
            const auto number_values = span_of(numbers);
            const auto key_values = span_of(keys);
            new (self) FlattenMapping{
                .numbers = {number_values.begin(), number_values.end()},
                .keys = {key_values.begin(), key_values.end()}};
          },
          "numbers"_a, "keys"_a, "A mapping from arrays saved before.")
      .def_prop_ro(
          "numbers",
          [](FlattenMapping &self) { return view_of(self.numbers, nb::find(self)); },
          "The numbers in ROOT, as a read-only int64 view.")
      .def_prop_ro(
          "keys", [](FlattenMapping &self) { return view_of(self.keys, nb::find(self)); },
          "The node keys before, as a read-only int64 view.");
}

// The submodel functions Nodes and the mathematical model share.
template <typename Class> void bind_submodel_registry(nb::class_<Class> &cls) {
  cls.def("add_submodel", &Class::add_submodel, "name"_a,
          "Add an empty submodel and return its id, a plain int for the "
          "`submodel` arguments.\n\n"
          "Two nodes may have the same number in different submodels. Every "
          "node without one belongs to ROOT. Names are case-insensitive, start "
          "with a letter and hold only letters, digits and \"_\". Raises "
          "ValueError for an invalid or taken name. Ids are never reused.")
      .def("rename_submodel", &Class::rename_submodel, "submodel"_a, "name"_a,
           "Rename a submodel; its id, nodes and formulas stay. ValueError for "
           "ROOT, an unknown id or a bad name.")
      .def("remove_submodel", &Class::remove_submodel, "submodel"_a,
           "Remove a submodel with all its nodes and their couplings. "
           "ValueError for ROOT or an unknown id.")
      .def("submodel_id", &Class::submodel_id, "name"_a,
           "The id of a submodel name, in any case, or None. \"root\" gives 0.")
      .def(
          "submodel_name",
          [](const Class &self, SubmodelId submodel) {
            return self.submodel_name(submodel);
          },
          "submodel"_a, "The stored name. ValueError for an unknown id.")
      .def("submodel_ids", &Class::submodel_ids,
           "The existing submodels, ROOT first, then by id.");
}

// flatten, unflatten, copy and flattened of the two model classes.
template <void (*record_copy)(nb::handle), typename Model>
void bind_flatten_and_copy(nb::class_<Model> &cls) {
  using pycanha::FlattenMapping;
  using Ids = std::vector<SubmodelId>;
  using Offsets = std::vector<NodeNum>;
  using Name = std::optional<std::string>;
  cls.def("flatten", nb::overload_cast<>(&Model::flatten),
          "Move the nodes of every submodel to ROOT, for tools without "
          "submodels; solving needs no flattening.\n\n"
          "ROOT nodes keep their numbers; node n of the j-th submodel (j = 1, "
          "2, ... in id order) becomes j * 10**k + n, with k the number of "
          "decimal digits of the largest number of the model. Couplings and "
          "formulas follow their nodes. The submodels stay registered, empty. "
          "Returns the FlattenMapping unflatten() takes.\n\n"
          "Raises ValueError, and changes nothing, when a new number is outside "
          "the range of the node numbers, two nodes would share one, or a "
          "formula uses a node that does not exist and whose number a moved "
          "node would take. A solver needs initialize() again.")
      .def(
          "flatten",
          [](Model &self, const Ids &submodels, const Offsets &offsets) {
            return self.flatten(submodels, offsets);
          },
          "submodels"_a, "offsets"_a,
          "The same with explicit offsets: node n of submodels[i] becomes "
          "offsets[i] + n. Every submodel with nodes needs one.")
      .def("unflatten", &Model::unflatten, "mapping"_a,
           "Return to its submodel every ROOT node whose number `mapping` "
           "lists.\n\n"
           "Nodes added since flatten() stay in ROOT; nodes removed since are "
           "skipped, and so are those whose submodel was removed, with a "
           "warning. Raises ValueError, and changes nothing, for a mapping "
           "that is not sorted, when a node already has the place one would "
           "get back, or for a formula as in flatten().")
      .def(
          "flattened",
          [](const Model &self, const Name &new_name, bool with_thermal_data) {
            return self.flattened(new_name, with_thermal_data);
          },
          "new_name"_a = nb::none(), "with_thermal_data"_a = false,
          nb::call_policy<utils::RecordCopy<record_copy>>(),
          "A flattened copy: copy(), then flatten() on the copy. Returns "
          "(copy, mapping). This model never changes, also when the flatten is "
          "refused.")
      .def(
          "flattened",
          [](const Model &self, const Ids &submodels, const Offsets &offsets,
             const Name &new_name, bool with_thermal_data) {
            return self.flattened(submodels, offsets, new_name, with_thermal_data);
          },
          "submodels"_a, "offsets"_a, "new_name"_a = nb::none(),
          "with_thermal_data"_a = false, nb::call_policy<utils::RecordCopy<record_copy>>(),
          "The same with the offset of each submodel given, see flatten().");
}

} // namespace pycanha::bindings::tmm
