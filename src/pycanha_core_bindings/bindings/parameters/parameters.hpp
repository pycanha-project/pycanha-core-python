#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings/parameters/callables.hpp"
#include "bindings/tmm/bulk.hpp"
#include "bindings/tmm/submodels.hpp"
#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::parameters {

// The matrix of a parameter given as a 2-D array.
inline pycanha::Parameters::ThermalValue to_matrix(nb::handle value) {
  using pycanha::Parameters;
  using nb::dlpack::dtype_code;
  using Integers =
      Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  nb::ndarray<nb::ro> array;
  const bool numeric = nb::try_cast(value, array);
  switch (numeric ? static_cast<dtype_code>(array.dtype().code) : dtype_code::Complex) {
  case dtype_code::Bool:
    return nb::cast<Parameters::MatrixRXb>(value);
  case dtype_code::Int:
  case dtype_code::UInt: {
    // The core keeps the integers of a matrix in 32 bits.
    const auto integers = nb::cast<Integers>(value);
    Parameters::MatrixRXi stored = integers.cast<int>();
    if (stored.cast<std::int64_t>() != integers) {
      throw std::overflow_error("An integer of the matrix does not fit in 32 bits; give the "
                                "matrix as floats");
    }
    return stored;
  }
  case dtype_code::Float:
    return nb::cast<Parameters::MatrixRXd>(value);
  default:
    throw nb::type_error("A matrix parameter takes booleans, integers or floats");
  }
}

// The value of a parameter given from Python. A numpy number, or an array of
// one number, is that number.
inline pycanha::Parameters::ThermalValue to_thermal_value(nb::handle value) {
  if (nb::isinstance<bool>(value)) {
    return nb::cast<bool>(value);
  }
  if (nb::isinstance<nb::int_>(value)) {
    std::int64_t integer = 0;
    if (!nb::try_cast(value, integer)) {
      throw std::overflow_error("An integer parameter must fit in 64 bits");
    }
    return integer;
  }
  if (nb::isinstance<nb::float_>(value)) {
    return nb::cast<double>(value);
  }
  if (nb::isinstance<nb::str>(value)) {
    return nb::cast<std::string>(value);
  }
  if (const nb::object ndim = nb::getattr(value, "ndim", nb::none()); !ndim.is_none()) {
    const int dimensions = nb::cast<int>(ndim);
    if (dimensions == 2) {
      return to_matrix(value);
    }
    if (dimensions == 0 || (dimensions == 1 && nb::len(value) == 1)) {
      // A number with no Python equivalent (numpy.longdouble) gives itself.
      if (const nb::object number = value.attr("item")(); !number.type().is(value.type())) {
        return to_thermal_value(number);
      }
    }
  }
  std::string message = "A parameter takes a bool, an int, a float, a str or a 2-D array, not ";
  message += nb::type_name(value.type()).c_str();
  if (nb::hasattr(value, "shape")) {
    const nb::object shape = value.attr("shape");
    message += std::string(" of shape ") + nb::str(shape).c_str();
  }
  throw nb::type_error(message.c_str());
}

inline nb::object to_python(const pycanha::Parameters::ThermalValue &value) {
  return std::visit([](const auto &item) -> nb::object { return nb::cast(item); }, value);
}

// Before every other module: Origin is the type of default arguments there,
// and nanobind converts a default to Python when the function is defined.
inline void register_origin(nb::module_ &m) {
  using pycanha::Origin;
  using pycanha::OriginRank;

  nb::enum_<Origin>(
      m, "Origin",
      "Who wrote a formula, a table, a coupling or a node value. A generator "
      "owns what it wrote under its origin: writing it again removes or "
      "overwrites it. Anything added one at a time is the user's.")
      .value("USER", Origin::user, "The user.")
      .value("CONDUCTION_BUILDER", Origin::conduction_builder,
             "The conduction builder that turns the geometry into the network.")
      .value("ETMS_READER", Origin::etms_reader,
             "The reader of geometry models in the .erg / .etms format.")
      .value("ESATAN_TMM_READER", Origin::esatan_tmm_reader,
             "The readers of thermal models (.d and .TMD files).")
      .value("STEPTAS_GMM_READER", Origin::steptas_gmm_reader,
             "The reader of geometry models in the STEP-TAS format.")
      .value("ORBITAL_LOADS", Origin::orbital_loads,
             "The writer of the loads of an orbit, as tables against time.")
      .value("RADIATIVE", Origin::radiative,
             "The radiative computation and the retracer, which write "
             "radiative couplings.")
      .value("NONE", Origin::none,
             "Nobody: a node value no one has given, left at its default. "
             "Anyone may write it.")
      .def("__str__", [](Origin origin) {
        return std::string(pycanha::to_string(origin));
      });

  nb::enum_<OriginRank>(
      m, "OriginRank",
      "The three precedence ranks of an origin, lowest first. A value made by "
      "a higher rank is never replaced by one made by a lower rank.",
      nb::is_arithmetic())
      .value("GENERATED", OriginRank::generated, "What pycanha computes.")
      .value("FILE", OriginRank::file, "A model file.")
      .value("USER", OriginRank::user, "What the user sets by hand.");

  m.def("rank", &pycanha::rank, "origin"_a, "The precedence rank of an origin.");
  m.def("may_overwrite", &pycanha::may_overwrite, "producer"_a, "stored"_a,
        "Whether a producer may write a stored value: when the value's maker "
        "ranks at most as high. A producer can always rewrite its own values.");
}

inline void register_tables(nb::module_ &m) {
  using pycanha::Table;
  using pycanha::TableGeneration;
  using pycanha::TableRange;

  nb::enum_<TableGeneration>(m, "TableGeneration",
                             "What Parameters.add_generated_table() did.")
      .value("ADDED", TableGeneration::added, "The table is new.")
      .value("OVERWRITTEN", TableGeneration::overwritten,
             "A table of the same name, whose origin ranks the same or lower, "
             "had its data replaced.")
      .value("KEPT_USER", TableGeneration::kept_user,
             "A table of the user with the same name stays; nothing was "
             "written.")
      .value("KEPT_FILE", TableGeneration::kept_file,
             "A table of a file with the same name stays; nothing was written.");

  nb::class_<TableRange>(
      m, "TableRange",
      "A table whose arguments went outside its x range: when it happened "
      "first and how far the arguments went.")
      .def_ro("table", &TableRange::table, "The table's name.")
      .def_ro("first_time", &TableRange::first_time,
              "Model time of the first query outside the range [s]; NaN when "
              "the parameters have no \"time\".")
      .def_ro("first_argument", &TableRange::first_argument,
              "Argument of that query.")
      .def_ro("min_argument", &TableRange::min_argument,
              "Smallest argument outside the range.")
      .def_ro("max_argument", &TableRange::max_argument,
              "Largest argument outside the range.")
      .def_ro("x_min", &TableRange::x_min, "First x of the table.")
      .def_ro("x_max", &TableRange::x_max, "Last x of the table.")
      .def("__repr__", [](const TableRange &range) {
        return "<TableRange " + range.table + ">";
      });

  nb::class_<Table>(
      m, "Table",
      "A named 1-D table of a Parameters store, which formulas call as "
      "name(argument), as it was when it was read.\n\n"
      "A table may also be evaluated at a parameter, usually \"time\": its "
      "value there is published as a parameter with the table's name.")
      .def_prop_ro("name", [](const Table &self) { return self.name(); },
                   "The table's name.")
      .def_prop_ro(
          "lookup_table",
          // A copy, because Python cannot be given the const reference of C++.
          // Written from outside, the data would no longer match the slopes that
          // the table keeps next to it.
          [](const Table &self) -> pycanha::LookupTable1D { return self.lookup_table(); },
          "A copy of the data, with its methods. Writing to it changes no "
          "table: use Parameters.set_table_values() and set_table_x(), or "
          "remove the table and add it again to change its size.")
      .def_prop_ro("origin", &Table::origin, "Who wrote the table.")
      .def_prop_ro("evaluated_at",
                   [](const Table &self) { return self.evaluated_at(); },
                   "The parameter the table is evaluated at; empty for a table "
                   "that is only called from formulas.")
      .def("evaluate", &Table::evaluate, "argument"_a,
           "The value at an argument.")
      .def("slope", &Table::slope, "argument"_a,
           "The derivative at an argument: the slope of the segment with "
           "linear interpolation, zero for the stepped methods and beyond the "
           "ends of a CONSTANT extrapolation. At a point of the table it is "
           "the slope of the segment above it.");
}

inline void register_parameters(nb::module_ &m) {
  using pycanha::LookupTable1D;
  using pycanha::Origin;
  using pycanha::Parameters;
  using pycanha::Table;

  nb::class_<Parameters> cls(
      m, "Parameters",
      "Named parameter store for parametric studies.\n\n"
      "Stores values of type bool, int, float, str, or 2-D numpy\n"
      "array, keyed by string name. Used with Formulas to\n"
      "propagate parameter changes to the thermal network. A numpy\n"
      "number, or an array of one number, is stored as that number.");

  using Handle = Parameters::Parameter;
  nb::class_<Handle>(cls, "Parameter",
                     "One parameter of a store, whatever its name becomes. See "
                     "Parameters.get_parameter_handle().")
      .def("is_valid", &Handle::is_valid, "Whether the parameter still exists.")
      .def("get_idx", &Handle::get_idx, "Its internal index, or None when it is not valid.")
      .def("get_name", &Handle::get_name, "Its name now, or None when it is not valid.")
      .def(
          "get_value",
          [](const Handle &self) -> nb::object {
            const auto value = self.get_value();
            return value.has_value() ? to_python(*value) : nb::none();
          },
          "Its value now, or None when it is not valid.")
      .def(
          "set_value",
          [](Handle &self, const nb::object &value) { self.set_value(to_thermal_value(value)); },
          "value"_a, "Update its value, as Parameters.set_parameter().")
      .def("rename", &Handle::rename, "new_name"_a,
           "Rename it, as Parameters.rename_parameter(). The handle stays valid.")
      .def("remove", &Handle::remove,
           "Remove it, as Parameters.remove_parameter(). The handle is not valid "
           "any more.");

  cls.def(nb::init<>(), "Create an empty Parameters store.")
      .def(
          "add_parameter",
          [](Parameters &self, const std::string &name, const nb::object &value) {
            self.add_parameter(name, to_thermal_value(value));
          },
          "name"_a, "value"_a,
          "Add a new named parameter with the given value.")
      .def("remove_parameter", &Parameters::remove_parameter, "name"_a,
           "Remove a parameter by name.")
      .def(
          "get_parameter",
          [](Parameters &self, const std::string &name) {
            return to_python(self.get_parameter(name));
          },
          "name"_a, "Get the current value of a parameter.")
      .def("get_parameter_handle", &Parameters::get_parameter_handle, "name"_a,
           nb::keep_alive<0, 1>(),
           "A handle to one parameter, which follows it when it is renamed. It "
           "is not valid when there is no parameter with this name.")
      .def(
          "set_parameter",
          [](Parameters &self, const std::string &name, const nb::object &value) {
            self.set_parameter(name, to_thermal_value(value));
          },
          "name"_a, "value"_a, "Update the value of an existing parameter.")
      .def("rename_parameter", &Parameters::rename_parameter, "current_name"_a,
           "new_name"_a, "Rename a parameter.")
      .def("contains", &Parameters::contains, "name"_a,
           "Check whether a parameter with the given name exists.")
      .def("size", &Parameters::size, "Return the number of stored parameters.")
      .def("get_structure_version", &Parameters::get_structure_version,
           "Changes whenever a parameter or a table is added, removed or "
           "resized; new values leave it unchanged.")
      .def("get_idx", &Parameters::get_idx, "name"_a,
           "Get the internal index of a parameter by name, or None.")
      .def("get_size_of_parameter", &Parameters::get_size_of_parameter,
           "name"_a, "Get the byte size of a parameter's stored value.")
      .def("is_internal_parameter", &Parameters::is_internal_parameter,
           "name"_a, "Check whether a parameter is marked as internal.")
      .def_prop_ro(
          "data",
          [](Parameters &self) {
            nb::dict result;
            for (const auto &[key, value] : self.data()) {
              result[nb::cast(key)] = to_python(value);
            }
            return result;
          },
          "Dictionary of all parameter name-value pairs.")
      // ── Tables ──────────────────────────────────────────────────────
      .def("add_table", &Parameters::add_table, "name"_a, "lookup_table"_a,
           "evaluated_at"_a = "",
           "Add a table, which formulas then call as name(argument).\n\n"
           "Tables share the name space of the parameters, whatever the case. "
           "A name cannot be an entity token (T, C, QS, QA, QE, QI, QR, GL, "
           "GR), \"time\", or a function or constant of the expressions. With "
           "evaluated_at (a parameter, usually \"time\"), the table is looked "
           "up at that parameter every time the formulas are applied and its "
           "value is published as a parameter with the table's name.\n\n"
           "Raises ValueError for a refused name or argument and RuntimeError "
           "during a solve.")
      .def("add_generated_table", &Parameters::add_generated_table, "origin"_a,
           "name"_a, "lookup_table"_a, "evaluated_at"_a = "",
           "Add a table as a generator (ValueError for the origin USER).\n\n"
           "A table of the same name whose origin ranks higher (user over file "
           "over generated) stays, with a WARN; one that ranks the same or "
           "lower has its data and origin replaced.")
      .def("remove_table", &Parameters::remove_table, "name"_a,
           "Remove a table. False when there is none. The formulas that call "
           "it are listed by the next validation.")
      .def("has_table", &Parameters::has_table, "name"_a,
           "Whether there is a table with this name.")
      .def(
          "find_table",
          [](const Parameters &self, const std::string &name) -> std::optional<Table> {
            const Table *table = self.find_table(name);
            return table == nullptr ? std::nullopt : std::optional<Table>(*table);
          },
          "name"_a, "A copy of a table, or None when there is none.")
      .def(
          "table", [](const Parameters &self, const std::string &name) { return self.table(name); },
          "name"_a, "A copy of a table. Raises IndexError when there is none.")
      .def("table_names", &Parameters::table_names, "Names of the tables.")
      .def(
          "set_table_values",
          [](Parameters &self, const std::string &name,
             const tmm::DoubleArray &values) {
            self.set_table_values(name, tmm::span_of(values));
          },
          "name"_a, "values"_a,
          "Overwrite the y values of a table in place.\n\n"
          "The size must not change, and the first and last values of a "
          "PERIODIC table must be equal: ValueError otherwise, and nothing is "
          "written. It is a change of values, not of structure, so a callback "
          "may call it during a solve.")
      .def(
          "set_table_x",
          [](Parameters &self, const std::string &name, const tmm::DoubleArray &x) {
            self.set_table_x(name, tmm::span_of(x));
          },
          "name"_a, "x"_a,
          "Overwrite the x values of a table in place. The size must not "
          "change and x must be strictly increasing. See set_table_values.")
      .def("update_evaluated_tables", &Parameters::update_evaluated_tables,
           "Look up every table evaluated at a parameter and publish its "
           "value, as applying the formulas does.")
      .def("table_ranges", &Parameters::table_ranges,
           "The tables queried outside their range since the last reset, by "
           "name. A solve resets them at its start and logs them at its end.")
      .def("reset_table_ranges", &Parameters::reset_table_ranges,
           "Forget the queries outside the range of the tables.");
}

inline void register_entities(nb::module_ &m) {
  using pycanha::Entity;
  using pycanha::EntityType;
  using pycanha::NodeNum;
  using pycanha::SubmodelId;
  using pycanha::ThermalNetwork;

  nb::enum_<EntityType>(m, "EntityType",
                        "Type of thermal entity in the network.")
      .value("T", EntityType::t, "Temperature")
      .value("C", EntityType::c, "Thermal capacity")
      .value("QS", EntityType::qs, "Solar heat load")
      .value("QA", EntityType::qa, "Albedo heat load")
      .value("QE", EntityType::qe, "Earth IR heat load")
      .value("QI", EntityType::qi, "Internal heat load")
      .value("QR", EntityType::qr, "Other heat load")
      .value("GL", EntityType::gl, "Conductive coupling")
      .value("GR", EntityType::gr, "Radiative coupling")
      .export_values();

  const char *one_node_doc = "The same for a node of a submodel, given by its id.";
  const char *two_node_doc =
      "The same for nodes of submodels, given by their ids (0 for ROOT).";

  nb::class_<Entity> entity(
      m, "Entity",
      "Reference to a value in the thermal network.\n\n"
      "An Entity points to a specific node attribute (T, C, QI, etc.)\n"
      "or coupling value (GL, GR) in a ThermalNetwork. Use the static\n"
      "factory methods (Entity.make, Entity.t, Entity.gl, etc.) or\n"
      "Entity.from_string to create instances.\n\n"
      "As text, a node of a submodel is written \"name:number\": T:panel:5,\n"
      "GL(panel:5,12). The entity keeps addressing the same node when its\n"
      "submodel is renamed.");
  utils::def_value_eq<Entity>(entity);
  entity
      // Equal entities hash equal, so they work as dictionary keys.
      .def("__hash__", [](const Entity &self) { return Entity::Hash{}(self); })
      // ── Static factory methods ──────────────────────────────────────
      .def_static("make",
                  nb::overload_cast<ThermalNetwork &, EntityType, NodeNum, NodeNum>(
                      &Entity::make),
                  "network"_a, "type"_a,
                  "node_1"_a = Entity::invalid_node,
                  "node_2"_a = Entity::invalid_node, nb::keep_alive<0, 1>(),
                  "Create an entity from type and node numbers.")
      .def_static(
          "from_string",
          [](ThermalNetwork &network, const std::string &text) {
            return Entity::from_string(network, text);
          },
          "network"_a, "text"_a, nb::keep_alive<0, 1>(),
          "Parse an entity from string (e.g. 'T1', 'GL(1,2)', 'T:panel:5', "
          "'GL(panel:5,12)'), in any case and spacing.\n\n"
          "Returns None if the string cannot be parsed or names an unknown "
          "submodel.")
      .def_static("from_internal_symbol", &Entity::from_internal_symbol,
                  "network"_a, "symbol"_a, nb::keep_alive<0, 1>(),
                  "Parse an entity from internal symbol format.")
      // Short-name convenience factories
      .def_static("t",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::t),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a temperature entity for a node.")
      .def_static("c",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::c),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a thermal capacity entity for a node.")
      .def_static("qs",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::qs),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a solar heat load entity for a node.")
      .def_static("qa",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::qa),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an albedo heat load entity for a node.")
      .def_static("qe",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::qe),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an Earth IR heat load entity for a node.")
      .def_static("qi",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::qi),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an internal heat load entity for a node.")
      .def_static("qr",
                  nb::overload_cast<ThermalNetwork &, NodeNum>(&Entity::qr),
                  "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an other heat load entity for a node.")
      .def_static("gl",
                  nb::overload_cast<ThermalNetwork &, NodeNum, NodeNum>(&Entity::gl),
                  "network"_a, "node_1"_a, "node_2"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a conductive coupling entity.")
      .def_static("gr",
                  nb::overload_cast<ThermalNetwork &, NodeNum, NodeNum>(&Entity::gr),
                  "network"_a, "node_1"_a, "node_2"_a,
                  nb::keep_alive<0, 1>(), "Create a radiative coupling entity.")
      // Nodes of submodels
      .def_static("make",
                  nb::overload_cast<ThermalNetwork &, EntityType, NodeNum, NodeNum,
                                    SubmodelId, SubmodelId>(&Entity::make),
                  "network"_a, "type"_a, "node_1"_a = Entity::invalid_node,
                  "node_2"_a = Entity::invalid_node, nb::kw_only(), "submodel_1"_a,
                  "submodel_2"_a, nb::keep_alive<0, 1>(),
                  "The same for nodes of submodels, given by their ids (0 for "
                  "ROOT). node_2 and submodel_2 do not matter for a one-node "
                  "type.")
      .def_static("from_keys", &Entity::from_keys, "network"_a, "type"_a,
                  "key_1"_a = Entity::invalid_node, "key_2"_a = Entity::invalid_node,
                  nb::keep_alive<0, 1>(),
                  "Create an entity from node keys (see tmm.node_key_make).")
      .def_static("t",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::t),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("c",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::c),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("qs",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::qs),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("qa",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::qa),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("qe",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::qe),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("qi",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::qi),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("qr",
                  nb::overload_cast<ThermalNetwork &, NodeNum, SubmodelId>(&Entity::qr),
                  "network"_a, "node"_a, nb::kw_only(), "submodel"_a,
                  nb::keep_alive<0, 1>(), one_node_doc)
      .def_static("gl",
                  nb::overload_cast<ThermalNetwork &, NodeNum, NodeNum, SubmodelId,
                                    SubmodelId>(&Entity::gl),
                  "network"_a, "node_1"_a, "node_2"_a, nb::kw_only(), "submodel_1"_a,
                  "submodel_2"_a, nb::keep_alive<0, 1>(), two_node_doc)
      .def_static("gr",
                  nb::overload_cast<ThermalNetwork &, NodeNum, NodeNum, SubmodelId,
                                    SubmodelId>(&Entity::gr),
                  "network"_a, "node_1"_a, "node_2"_a, nb::kw_only(), "submodel_1"_a,
                  "submodel_2"_a, nb::keep_alive<0, 1>(), two_node_doc)
      // Long-name convenience factories
      .def_static("temperature", &Entity::temperature, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.t().")
      .def_static("capacity", &Entity::capacity, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.c().")
      .def_static("solar_heat", &Entity::solar_heat, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.qs().")
      .def_static("albedo_heat", &Entity::albedo_heat, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.qa().")
      .def_static("earth_ir", &Entity::earth_ir, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.qe().")
      .def_static("internal_heat", &Entity::internal_heat, "network"_a,
                  "node"_a, nb::keep_alive<0, 1>(), "Alias for Entity.qi().")
      .def_static("other_heat", &Entity::other_heat, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(), "Alias for Entity.qr().")
      .def_static("conductive", &Entity::conductive, "network"_a, "node_1"_a,
                  "node_2"_a, nb::keep_alive<0, 1>(), "Alias for Entity.gl().")
      .def_static("radiative", &Entity::radiative, "network"_a, "node_1"_a,
                  "node_2"_a, nb::keep_alive<0, 1>(), "Alias for Entity.gr().")
      // ── Instance methods ────────────────────────────────────────────
      .def_prop_ro("type", &Entity::type,
                   "Entity type (EntityType enum value).")
      .def_prop_ro(
          "token", [](const Entity &self) { return std::string(self.token()); },
          "Entity type token string (e.g. 'T', 'GL').")
      .def_prop_ro("node_1", &Entity::node_1, "First node number.")
      .def_prop_ro("node_2", &Entity::node_2,
                   "Second node number (-1 for single-node entities).")
      .def_prop_ro("submodel_1", &Entity::submodel_1, "Submodel of the first node.")
      .def_prop_ro("submodel_2", &Entity::submodel_2, "Submodel of the second node.")
      .def_prop_ro("key_1", &Entity::key_1,
                   "Node key of the first node (see tmm.node_key_make): its number "
                   "in ROOT.")
      .def_prop_ro("key_2", &Entity::key_2, "Node key of the second node.")
      .def_prop_ro("network", &Entity::network, nb::rv_policy::reference_internal,
                   "The network of the nodes.")
      .def_prop_ro("node_count", &Entity::node_count,
                   "Number of nodes this entity type references (0, 1, or 2).")
      .def_prop_ro("writable", &Entity::writable,
                   "Whether the entity's value can be set.")
      .def("exists", &Entity::exists,
           "Check if the referenced node/coupling exists in the network.")
      .def("get_value", &Entity::get_value,
           "Get the current value (NaN if invalid).")
      .def("set_value", &Entity::set_value, "value"_a,
           "Set the value. Returns True on success, False on failure.")
      .def("string_representation", &Entity::string_representation,
           "Human-readable string, e.g. 'T1', 'GL(1,2)'; a node of a submodel "
           "with its current name, 'T:panel:5'.")
      .def("internal_symbol_name", &Entity::internal_symbol_name,
           "Internal symbol name for formula preprocessing.")
      .def("is_same_as", &Entity::is_same_as, "other"_a,
           "Check if this entity references the same value as another.")
      .def(
          "get_value_pointer",
          [](Entity &self) {
            return reinterpret_cast<std::uintptr_t>(self.get_value_ref());
          },
          "Memory address of the referenced value for formula binding.")
      .def("__repr__", [](const Entity &self) {
        return "<Entity " + self.string_representation() + ">";
      });
}

// `object` keeps `owner` alive: a formula and an entity hold plain pointers
// into the network and the parameters.
inline nb::object attached(nb::object object, nb::handle owner) {
  nb::keep_alive_obj(object, owner);
  return object;
}

inline nb::typed<nb::list, pycanha::Entity>
entity_list(const std::vector<pycanha::Entity> &entities, nb::handle owner) {
  nb::typed<nb::list, pycanha::Entity> list;
  for (const pycanha::Entity &entity : entities) {
    list.append(attached(nb::cast(entity), owner));
  }
  return list;
}

// {name: [entity, ...]} of a FormulaDependencies.
inline nb::typed<nb::dict, nb::str, nb::typed<nb::list, pycanha::Entity>>
entities_by_name(
    const std::unordered_map<std::string, std::vector<pycanha::Entity>> &targets,
    nb::handle owner) {
  nb::typed<nb::dict, nb::str, nb::typed<nb::list, pycanha::Entity>> result;
  for (const auto &[name, entities] : targets) {
    result[nb::cast(name)] = entity_list(entities, owner);
  }
  return result;
}

// Keeps the data of an array alive as long as `object`: a template slot
// refers to it.
template <typename Array> void keep_array(nb::handle object, const Array &array) {
  nb::keep_alive_cb(object, new Array(array), [](void *kept) noexcept {
    delete static_cast<Array *>(kept);
  });
}

// Walks a collection one formula at a time. The core's iterator is a position
// in the collection's list, so it is only used while that list is the one it
// was made for.
class FormulaIterator {
public:
  explicit FormulaIterator(const pycanha::Formulas &formulas)
      : _formulas(&formulas), _current(formulas.formulas().begin()),
        _end(formulas.formulas().end()), _version(formulas.structure_version()) {}

  std::shared_ptr<pycanha::Formula> next() {
    // The end moves when the collection drops the places of removed formulas,
    // which is no change of the formulas and keeps the version.
    if ((_formulas->structure_version() != _version) ||
        !(_formulas->formulas().end() == _end)) {
      throw std::runtime_error("The formulas changed during the iteration");
    }
    if (_current == _end) {
      throw nb::stop_iteration();
    }
    auto formula = *_current;
    ++_current;
    return formula;
  }

private:
  const pycanha::Formulas *_formulas;
  pycanha::Formulas::Range::Iterator _current;
  pycanha::Formulas::Range::Iterator _end;
  std::uint64_t _version;
};

inline void register_formulas(nb::module_ &m) {
  using pycanha::CallableFormula;
  using pycanha::DerivativeParameterRegistry;
  using pycanha::Entity;
  using pycanha::ExpressionFormula;
  using pycanha::FailedFormula;
  using pycanha::Formula;
  using pycanha::FormulaDependencies;
  using pycanha::FormulaKind;
  using pycanha::Formulas;
  using pycanha::FormulaTemplate;
  using pycanha::GeneratedFormula;
  using pycanha::GenerationReport;
  using pycanha::NodeSlot;
  using pycanha::NumberSlot;
  using pycanha::SubmodelColumn;
  using pycanha::Origin;
  using pycanha::Parameters;
  using pycanha::ThermalNetwork;

  nb::class_<DerivativeParameterRegistry>(
      m, "DerivativeParameterRegistry",
      "Ordered registry of parameters used for derivative and Jacobian output.")
      .def(nb::init<>(), "Create an empty derivative-parameter registry.")
      .def(nb::init<std::shared_ptr<Parameters>>(), "parameters"_a,
           "Create a derivative-parameter registry associated with a "
           "Parameters store.")
      .def("associate", &DerivativeParameterRegistry::associate, "parameters"_a,
           "Associate this registry with a Parameters store.")
      .def("add_parameter", &DerivativeParameterRegistry::add_parameter,
           "parameter_name"_a,
           "Append a parameter to the ordered derivative subset.")
      .def("remove_parameter", &DerivativeParameterRegistry::remove_parameter,
           "parameter_name"_a, "Remove a parameter from the derivative subset.")
      .def("contains", &DerivativeParameterRegistry::contains,
           "parameter_name"_a,
           "Return whether the parameter is in the derivative subset.")
      .def_prop_ro("parameter_names",
                   &DerivativeParameterRegistry::parameter_names,
                   "Ordered derivative-parameter names.");

  nb::enum_<FormulaKind>(
      m, "FormulaKind",
      "What a formula reads. It decides how the formula is evaluated and "
      "whether it has derivatives.")
      .value("CONSTANT", FormulaKind::Constant, "Nothing: only numbers.")
      .value("PARAMETERS", FormulaKind::Parameters,
             "Parameters only, including the time, the values of tables "
             "evaluated at a parameter, and table calls. These are the "
             "formulas with derivatives.")
      .value("ENTITIES", FormulaKind::Entities,
             "At least one entity (temperature, capacity, load or coupling).")
      .value("CALLABLE", FormulaKind::Callable,
             "It runs a function, which may read anything: it counts as "
             "reading every entity.");

  nb::class_<Formula> formula(
      m, "Formula",
      "Base of the formulas. A formula sets one target entity. The formulas "
      "of a model run in insertion order, so one may read what an earlier one "
      "set; the Formulas collection evaluates them.\n\n"
      "Two formulas compare equal when they have the same target.");
  utils::def_value_eq<Formula>(formula);
  formula
      .def_prop_ro(
          "entity", [](const Formula &self) { return self.entity(); },
          nb::keep_alive<0, 1>(), "The target.")
      .def_prop_ro("kind", &Formula::kind, "What the formula reads.")
      .def_prop_ro("origin", &Formula::origin,
                   "Who wrote the formula. Set by the collection when the "
                   "formula is added.")
      .def_prop_ro(
          "parameter_dependencies",
          [](const Formula &self) { return self.parameter_dependencies(); },
          "Names of the parameters the formula reads, in input order.")
      .def_prop_ro(
          "entity_dependencies",
          [](nb::handle_t<Formula> self) {
            return entity_list(nb::cast<const Formula &>(self).entity_dependencies(),
                               self);
          },
          "Entities (temperatures, capacities, loads, couplings) the formula "
          "reads.")
      .def_prop_ro(
          "table_dependencies",
          [](const Formula &self) { return self.table_dependencies(); },
          "Names of the tables the formula calls.")
      .def("calculate_derivatives", &Formula::calculate_derivatives,
           "Calculate the derivatives with respect to the parameters the "
           "formula reads, for the current values.")
      .def("get_value", &Formula::get_value,
           "The value the formula gives for the current model values. For a "
           "CallableFormula, the last value written.")
      .def(
          "get_derivative_values",
          [](Formula &self) -> std::optional<std::vector<double>> {
            const auto *values = self.get_derivative_values();
            return values == nullptr ? std::nullopt : std::optional(*values);
          },
          "The derivatives of the last calculate_derivatives(), in the order of "
          "parameter_dependencies: empty before the first one, None for a "
          "formula without derivatives.")
      .def(
          "clone",
          [](const Formula &self) {
            return std::shared_ptr<Formula>(self.clone());
          },
          nb::keep_alive<0, 1>(), "An independent copy of this formula.");

  nb::class_<ExpressionFormula, Formula>(
      m, "ExpressionFormula",
      "Any expression of numbers, parameters, table calls and, when given a "
      "network, entities (\"k * (T1 + T2) / 2\", \"GL(1,2)\").\n\n"
      "Derivatives exist for the formulas that read only parameters.")
      .def(nb::init<const Entity &, double>(), "entity"_a, "value"_a,
           nb::keep_alive<1, 2>(), "A constant value for the entity.")
      .def(
          "__init__",
          [](ExpressionFormula *self, const Entity &entity,
             Parameters &parameters, const std::string &expression,
             ThermalNetwork *network) {
            new (self) ExpressionFormula(entity, parameters, expression, network);
          },
          "entity"_a, "parameters"_a, "expression"_a, "network"_a = nb::none(),
          nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(), nb::keep_alive<1, 5>(),
          "An expression for the entity. Without a network it can read no "
          "entity. Raises ValueError for an expression that does not parse, "
          "reads an unknown name or calls an unknown function.")
      .def_prop_ro(
          "expression", [](const ExpressionFormula &self) { return self.expression(); },
          "The expression, printed from the formula's numbers and node numbers.");

  nb::class_<CallableFormula, Formula>(
      m, "CallableFormula",
      "Runs a function of no arguments and writes the value it returns to the "
      "target.\n\n"
      "It runs every time the formulas are applied, at its position in the "
      "insertion order. What it reads cannot be known, so it counts as reading "
      "every entity: it lists no dependencies, has no derivatives, and every "
      "formula after it may depend on its result. An exception it raises "
      "reaches the caller of apply_formulas() or solve(), and so does the "
      "TypeError for a result that is no number.")
      .def(
          "__init__",
          [](CallableFormula *self, const Entity &entity, nb::callable function) {
            new (self) CallableFormula(
                entity, FunctionCall{std::make_shared<StoredFunction>(
                            std::move(function), entity.string_representation())});
          },
          "entity"_a, "function"_a.sig("collections.abc.Callable[[], float]"),
          nb::keep_alive<1, 2>(), "A formula that runs a function for the entity.")
      .def_prop_ro(
          "function",
          [](const CallableFormula &self) {
            return nb::borrow(function_call_of(self)->stored->get());
          },
          "The function.");

  nb::class_<GeneratedFormula>(m, "GeneratedFormula",
                               "One formula a generator writes.")
      .def(
          "__init__",
          [](GeneratedFormula *self, const Entity &target, std::string expression) {
            new (self) GeneratedFormula{.target = target,
                                        .expression = std::move(expression)};
          },
          "target"_a, "expression"_a, nb::keep_alive<1, 2>(),
          "An expression for a target entity.")
      .def_prop_ro(
          "target", [](const GeneratedFormula &self) { return self.target; },
          nb::keep_alive<0, 1>(), "The target.")
      .def_ro("expression", &GeneratedFormula::expression, "The expression.");

  nb::class_<FormulaTemplate>(
      m, "FormulaTemplate",
      "A formula written once for many formulas, with named slots.\n\n"
      "{a} inside an entity (T{a}, GL({a},{b})) takes a node number, {g} on its "
      "own a number: target \"GL({a},{b})\", expression \"{g} * k_al((T{a} + "
      "T{b}) / 2)\". The target must be one entity.")
      .def(
          "__init__",
          [](FormulaTemplate *self, std::string target, std::string expression) {
            new (self) FormulaTemplate{.target = std::move(target),
                                       .expression = std::move(expression)};
          },
          "target"_a, "expression"_a, "A template from its two texts.")
      .def_rw("target", &FormulaTemplate::target, "The target, with node slots.")
      .def_rw("expression", &FormulaTemplate::expression,
              "The expression, with node and number slots.");

  nb::class_<NodeSlot>(
      m, "NodeSlot",
      "The node numbers of a slot of a FormulaTemplate, one per formula. An "
      "int64 array is read in place when the formulas are added, and kept "
      "alive until then.")
      .def(
          "__init__",
          [](nb::pointer_and_handle<NodeSlot> self, std::string name,
             const tmm::InArray<NodeNum> &values, const tmm::SubmodelArg &submodels) {
            // The slot refers to the array and to the ids: both live as long as
            // the Python object.
            auto ids = std::make_unique<tmm::SubmodelIds>(submodels);
            SubmodelColumn column{.scalar = ids->scalar(), .array = {}};
            if (!ids->is_scalar()) {
              column.array = ids->array(0);
              if (column.array.size() != values.shape(0)) {
                throw std::invalid_argument("NodeSlot '" + name + "': " +
                                            std::to_string(column.array.size()) +
                                            " submodels for " +
                                            std::to_string(values.shape(0)) + " values");
              }
            }
            new (self.p) NodeSlot{.name = std::move(name),
                                  .values = tmm::span_of(values),
                                  .submodels = column};
            keep_array(self.h, values);
            nb::keep_alive_cb(self.h, ids.release(), [](void *kept) noexcept {
              delete static_cast<tmm::SubmodelIds *>(kept);
            });
          },
          "name"_a, "values"_a, nb::kw_only(), "submodels"_a = 0,
          "The values of the slot `name`. `submodels` is the submodel id of "
          "every node (0, ROOT, by default), or an array with one per node.")
      .def_ro("name", &NodeSlot::name, "The slot's name in the template.")
      .def_prop_ro(
          "values",
          [](NodeSlot &self) { return tmm::view_of(self.values, nb::find(self)); },
          "The node numbers, as a read-only view.")
      .def_prop_ro(
          "submodels",
          [](const NodeSlot &self) -> nb::object {
            if (self.submodels.array.empty()) {
              return nb::cast(self.submodels.scalar);
            }
            return nb::cast(tmm::ids_to_numpy(self.submodels.array));
          },
          nb::sig("def submodels(self, /) -> int | "
                  "numpy.typing.NDArray[numpy.uint16]"),
          "The submodel id of every node, or an array with one per node.");

  nb::class_<NumberSlot>(
      m, "NumberSlot",
      "The numbers of a slot of a FormulaTemplate, one per formula. A float64 "
      "array is read in place when the formulas are added, and kept alive "
      "until then.")
      .def(
          "__init__",
          [](nb::pointer_and_handle<NumberSlot> self, std::string name,
             const tmm::DoubleArray &values) {
            new (self.p) NumberSlot{.name = std::move(name),
                                    .values = tmm::span_of(values)};
            keep_array(self.h, values);
          },
          "name"_a, "values"_a, "The values of the slot `name`.")
      .def_ro("name", &NumberSlot::name, "The slot's name in the template.")
      .def_prop_ro(
          "values",
          [](NumberSlot &self) { return tmm::view_of(self.values, nb::find(self)); },
          "The numbers, as a read-only view.");

  nb::class_<FailedFormula>(m, "FailedFormula",
                            "A generated formula that was not added, and why.")
      .def_prop_ro(
          "target", [](const FailedFormula &self) { return self.target; },
          nb::keep_alive<0, 1>(), "The target.")
      .def_ro("message", &FailedFormula::message, "Why it was refused.")
      .def("__repr__", [](const FailedFormula &failed) {
        return "<FailedFormula " + failed.target.string_representation() + ": " +
               failed.message + ">";
      });

  nb::class_<GenerationReport>(
      m, "GenerationReport",
      "What Formulas.add_generated_formulas() did with each formula it was "
      "given.")
      .def_ro("added", &GenerationReport::added,
              "Added where the target had no formula.")
      .def_ro("replaced", &GenerationReport::replaced,
              "Added in place of a formula on the same target whose origin "
              "ranks the same or lower, which was removed.")
      .def_ro("kept_formula", &GenerationReport::kept_formula,
              "Not added: the target already had a formula whose origin ranks "
              "higher, which stays.")
      .def_ro("kept_value", &GenerationReport::kept_value,
              "Not added: the value of the target was made by an origin that "
              "ranks higher, which stays.")
      .def_prop_ro(
          "failed",
          [](nb::handle_t<GenerationReport> self) {
            nb::typed<nb::list, FailedFormula> failed;
            for (const FailedFormula &formula :
                 nb::cast<const GenerationReport &>(self).failed) {
              failed.append(attached(nb::cast(formula), self));
            }
            return failed;
          },
          "Not added: the expression was refused or reads an entity that does "
          "not exist. A formula already on the target stays.")
      .def("__repr__", [](const GenerationReport &report) {
        return "<GenerationReport added=" + std::to_string(report.added) +
               " replaced=" + std::to_string(report.replaced) +
               " kept_formula=" + std::to_string(report.kept_formula) +
               " kept_value=" + std::to_string(report.kept_value) +
               " failed=" + std::to_string(report.failed.size()) + ">";
      });

  nb::class_<FormulaDependencies>(
      m, "FormulaDependencies",
      "The targets of the formulas grouped by what they read. Each list keeps "
      "the insertion order and names a target once.")
      .def_prop_ro(
          "parameters",
          [](nb::handle_t<FormulaDependencies> self) {
            return entities_by_name(
                nb::cast<const FormulaDependencies &>(self).parameters, self);
          },
          "By the name of the parameter they read.")
      .def_prop_ro(
          "entities",
          [](nb::handle_t<FormulaDependencies> self) {
            nb::typed<nb::dict, Entity, nb::typed<nb::list, Entity>> targets;
            for (const auto &[entity, readers] :
                 nb::cast<const FormulaDependencies &>(self).entities) {
              targets[attached(nb::cast(entity), self)] = entity_list(readers, self);
            }
            return targets;
          },
          "By the entity they read.")
      .def_prop_ro(
          "tables",
          [](nb::handle_t<FormulaDependencies> self) {
            return entities_by_name(nb::cast<const FormulaDependencies &>(self).tables,
                                    self);
          },
          "By the name of the table they call, as written in the formulas.");

  nb::class_<FormulaIterator>(m, "FormulaIterator",
                              "Iterator over the formulas of a collection.")
      .def("__iter__", [](nb::handle self) { return self; },
           nb::sig("def __iter__(self) -> FormulaIterator"))
      .def("__next__", &FormulaIterator::next, nb::keep_alive<0, 1>());

  nb::class_<Formulas>(
      m, "Formulas",
      "The formulas of a model, in insertion order.\n\n"
      "apply_formulas() propagates parameter changes to the network. A "
      "solver's initialize() compiles the formulas and its solve() applies "
      "them before every linear solve.\n\n"
      "Formulas written the same way apart from their numbers and node "
      "numbers are stored together, each with only its own numbers; a Formula "
      "object is built each time one is asked for, and holds no state of the "
      "collection.",
      nb::type_slots(formulas_gc_slots))
      .def(nb::init<>(), "Create an empty Formulas collection.")
      .def(nb::init<std::shared_ptr<ThermalNetwork>,
                    std::shared_ptr<Parameters>>(),
           "network"_a, "parameters"_a,
           "Create a Formulas collection with associated network and "
           "parameters.")
      .def("associate", &Formulas::associate, "network"_a, "parameters"_a,
           "Associate this collection with a network and parameters store.")
      .def_prop_ro("network", &Formulas::network,
                   nb::sig("def network(self) -> pycanha_core.tmm.ThermalNetwork | None"),
                   "The associated network, or None.")
      .def_prop_ro("parameters", &Formulas::parameters,
                   nb::sig("def parameters(self) -> Parameters | None"),
                   "The associated parameters, or None.")
      .def("create_formula", &Formulas::create_formula, "entity"_a,
           "formula_string"_a, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>(),
           "Parse the expression and build its formula, without adding it.")
      .def("add_formula",
           nb::overload_cast<const Entity &, double>(&Formulas::add_formula),
           "entity"_a, "value"_a,
           "Add a constant for an Entity target. Raises ValueError when the "
           "target already has a formula.")
      .def("add_formula",
           nb::overload_cast<std::string_view, double>(&Formulas::add_formula),
           "entity"_a, "value"_a, "Add a constant for a target given as text (\"QI1\").")
      .def("add_formula",
           nb::overload_cast<const Entity &, const std::string &>(
               &Formulas::add_formula),
           "entity"_a, "formula_string"_a,
           "Add an expression for an Entity target. Raises ValueError when the "
           "target already has a formula, or for an expression that is refused.")
      .def("add_formula",
           nb::overload_cast<std::string_view, const std::string &>(
               &Formulas::add_formula),
           "entity"_a, "formula_string"_a,
           "Add an expression for a target given as text (\"GL(1,2)\").")
      .def(
          "add_formula",
          [](Formulas &self, const Formula &formula) {
            self.add_formula(formula);
            if (const auto *callable = dynamic_cast<const CallableFormula *>(&formula)) {
              HeldFunctions::instance().add(self, function_call_of(*callable)->stored);
            }
          },
          "formula"_a,
          "Add a copy of a formula. Whatever its origin, the copy is a user "
          "formula.")
      .def(
          "add_callable_formula",
          [](Formulas &self, const Entity &entity, nb::callable function) {
            auto stored = std::make_shared<StoredFunction>(std::move(function),
                                                           entity.string_representation());
            self.add_callable_formula(entity, FunctionCall{stored});
            HeldFunctions::instance().add(self, stored);
          },
          "entity"_a, "function"_a.sig("collections.abc.Callable[[], float]"),
          "Add a formula that runs a function of no arguments at its position "
          "in the insertion order and writes the value it returns to the "
          "target. See CallableFormula.")
      .def(
          "add_callable_formula",
          [](Formulas &self, std::string_view entity, nb::callable function) {
            auto stored =
                std::make_shared<StoredFunction>(std::move(function), std::string(entity));
            self.add_callable_formula(entity, FunctionCall{stored});
            HeldFunctions::instance().add(self, stored);
          },
          "entity"_a, "function"_a.sig("collections.abc.Callable[[], float]"),
          "Add a formula that runs a function, for a target given as text.")
      .def(
          "add_formulas",
          [](Formulas &self, const FormulaTemplate &shape,
             const std::vector<NodeSlot> &nodes,
             const std::vector<NumberSlot> &numbers) {
            self.add_formulas(shape, nodes, numbers);
          },
          "shape"_a, "nodes"_a = std::vector<NodeSlot>{},
          "numbers"_a = std::vector<NumberSlot>{},
          "Add one formula per slot value, all of the template's shape: the way "
          "to add many formulas that differ only in their nodes and numbers.\n\n"
          "Every formula is checked first. ValueError, and nothing is added, "
          "when a target already has a formula or appears twice, an entity read "
          "does not exist, a slot has no values or is not in the template, or "
          "the slots differ in length.")
      .def(
          "add_generated_formulas",
          [](Formulas &self, Origin origin,
             const std::vector<GeneratedFormula> &formulas) {
            return self.add_generated_formulas(origin, formulas);
          },
          "origin"_a, "formulas"_a, nb::keep_alive<0, 1>(),
          "Add the formulas a generator writes, in order, with its origin "
          "(ValueError for USER and NONE).\n\n"
          "Origins rank user over file over generated. A target whose formula "
          "or value was made by a higher rank keeps it and the new formula is "
          "dropped. Otherwise a formula already on the target is "
          "removed and the new one goes to the end of the list. A formula that "
          "is refused is skipped and reported. One WARN per call sums up the "
          "collisions and failures.")
      .def(
          "add_generated_formulas",
          [](Formulas &self, Origin origin, const FormulaTemplate &shape,
             const std::vector<NodeSlot> &nodes,
             const std::vector<NumberSlot> &numbers) {
            return self.add_generated_formulas(origin, shape, nodes, numbers);
          },
          "origin"_a, "shape"_a, "nodes"_a = std::vector<NodeSlot>{},
          "numbers"_a = std::vector<NumberSlot>{}, nb::keep_alive<0, 1>(),
          "The same, for one formula per slot value of a template. A malformed "
          "call (see add_formulas) raises ValueError and adds nothing.")
      .def("remove_formulas", &Formulas::remove_formulas, "origin"_a,
           "Remove every formula of an origin and return how many. A generator "
           "calls it before writing its formulas again.")
      .def("move_formula",
           nb::overload_cast<const Entity &, const Entity &>(&Formulas::move_formula),
           "target"_a, "before"_a,
           "Move the formula of `target` to just before the formula of "
           "`before` in the insertion order. False, and nothing moves, when "
           "either has no formula. A solver needs initialize() again.")
      .def("move_formula",
           nb::overload_cast<std::string_view, std::string_view>(
               &Formulas::move_formula),
           "target"_a, "before"_a, "The same for targets given as text.")
      .def("move_formula_to_end",
           nb::overload_cast<const Entity &>(&Formulas::move_formula_to_end),
           "target"_a,
           "Move the formula of `target` to the end of the insertion order. "
           "False when it has none. A solver needs initialize() again.")
      .def("move_formula_to_end",
           nb::overload_cast<std::string_view>(&Formulas::move_formula_to_end),
           "target"_a, "The same for a target given as text.")
      .def("contains",
           nb::overload_cast<const Entity &>(&Formulas::contains, nb::const_),
           "entity"_a, "Whether an entity is the target of a formula.")
      .def("contains",
           nb::overload_cast<std::string_view>(&Formulas::contains, nb::const_),
           "entity"_a, "Whether an entity given as text is the target of a formula.")
      .def("__contains__",
           nb::overload_cast<const Entity &>(&Formulas::contains, nb::const_),
           "entity"_a)
      .def("__contains__",
           nb::overload_cast<std::string_view>(&Formulas::contains, nb::const_),
           "entity"_a)
      .def("find", nb::overload_cast<const Entity &>(&Formulas::find, nb::const_),
           "entity"_a, nb::keep_alive<0, 1>(),
           nb::sig("def find(self, entity: Entity) -> Formula | None"),
           "The formula whose target is `entity`, built for this call, or None.")
      .def("find", nb::overload_cast<std::string_view>(&Formulas::find, nb::const_),
           "entity"_a, nb::keep_alive<0, 1>(),
           nb::sig("def find(self, entity: str) -> Formula | None"),
           "The formula of a target given as text, or None.")
      .def("remove_formula",
           nb::overload_cast<const Entity &>(&Formulas::remove_formula),
           "entity"_a, "Remove the formula of a target. False when it has none.")
      .def("remove_formula",
           nb::overload_cast<std::string_view>(&Formulas::remove_formula),
           "entity"_a, "Remove the formula of a target given as text.")
      .def("validate_for_execution", &Formulas::validate_for_execution,
           "Check every formula: its target, inputs and called tables must "
           "exist. Raises RuntimeError naming the broken ones.")
      .def("compile_formulas", &Formulas::compile_formulas,
           "Compile the formulas, as a solver's initialize() does. It does "
           "nothing while they are current.\n\n"
           "Once compiled, adding or removing a formula edits the compiled "
           "program. Moving a formula, adding or removing a parameter, "
           "changing the nodes or the stored couplings, or adding a formula "
           "whose target or inputs do not exist makes it stale.")
      .def("apply_formulas", &Formulas::apply_formulas,
           "Publish the tables evaluated at a parameter; then, while `active`, "
           "evaluate the formulas and write their targets, compiling them "
           "first when they changed.\n\n"
           "Inside a solve nothing compiles: a stale program raises "
           "ModelChangedError.")
      .def("calculate_derivatives", &Formulas::calculate_derivatives,
           "Build the derivatives of every formula that reads only parameters, "
           "so that one without derivatives is reported now.")
      .def("lock_parameters_for_execution",
           &Formulas::lock_parameters_for_execution,
           "Lock the structure of the parameters, as a solve does while it "
           "runs. Formulas are not compiled until unlock_parameters().")
      .def("unlock_parameters", &Formulas::unlock_parameters,
           "Undo lock_parameters_for_execution().")
      .def("is_validation_current", &Formulas::is_validation_current,
           "Whether nothing the formulas point into changed since the last "
           "validation.")
      .def("is_compiled_current", &Formulas::is_compiled_current,
           "Whether nothing the formulas point into changed since the last "
           "compile.")
      .def_rw("debug_formulas", &Formulas::debug_formulas,
              "Log every formula's target and value at INFO as it is applied. "
              "Applying formulas one at a time is slower.")
      .def_prop_ro(
          "parameters_with_derivatives",
          [](Formulas &self) -> DerivativeParameterRegistry & {
            return self.parameters_with_derivatives();
          },
          nb::rv_policy::reference_internal,
          "Ordered registry of derivative-parameter names.")
      .def_rw("active", &Formulas::active,
              "Turns the formulas on or off. While it is False, "
              "apply_formulas() only publishes the tables evaluated at a "
              "parameter. It may change at any time, also in a callback during "
              "a solve.")
      .def("structure_version", &Formulas::structure_version,
           "Changes whenever a formula is added, removed (also by a value of a "
           "higher rank written on its target) or moved. Compiling and "
           "evaluating the formulas, and new values, leave it unchanged.")
      .def("dependencies", &Formulas::dependencies, nb::keep_alive<0, 1>(),
           "The targets of the formulas grouped by the parameters, entities and "
           "tables they read, built for this call.")
      .def("__len__", &Formulas::size)
      .def(
          "__iter__",
          [](const Formulas &self) { return FormulaIterator(self); },
          nb::keep_alive<0, 1>(),
          "Iterate over the formulas in insertion order, building each one as "
          "it is reached. RuntimeError when the formulas change in between.")
      .def_prop_ro(
          "formulas",
          [](nb::handle_t<Formulas> self) {
            nb::typed<nb::list, Formula> formulas;
            for (std::shared_ptr<Formula> formula :
                 nb::cast<const Formulas &>(self).formulas()) {
              formulas.append(attached(nb::cast(std::move(formula)), self));
            }
            return formulas;
          },
          "The formulas in insertion order, as a new list of Formula objects "
          "built for this call.");
}

} // namespace pycanha::bindings::parameters
