#pragma once

#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings/parameters/python_formulas.hpp"
#include "bindings/tmm/bulk.hpp"
#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::parameters {

// The derivatives of a formula with respect to the parameters it reads, in
// the order of parameter_dependencies, or None for a formula without them. A
// formula a collection hands out is built for the call and holds none yet:
// for one that reads only parameters they are calculated here, at the current
// parameter values.
inline nb::object derivative_values_to_object(pycanha::Formula &self) {
  auto *values = self.get_derivative_values();
  if ((values == nullptr || values->empty()) &&
      self.kind() == pycanha::FormulaKind::Parameters &&
      !self.parameter_dependencies().empty()) {
    self.calculate_derivatives();
    values = self.get_derivative_values();
  }
  if (values == nullptr) {
    return nb::none();
  }
  return nb::cast(*values);
}

// A formula the collection built, or none. The methods that return one keep
// the collection alive (keep_alive<0, 1>), since such a formula reads the
// collection's network and parameters.
inline std::optional<std::shared_ptr<pycanha::Formula>>
optional_formula(std::shared_ptr<pycanha::Formula> formula) {
  if (formula == nullptr) {
    return std::nullopt;
  }
  return formula;
}

// The Python function of a callable formula, or null for a function set in
// C++.
inline const PythonFormulaFunction *python_function(const pycanha::CallableFormula &formula) {
  return formula.function().target<PythonFormulaFunction>();
}

// A list of `items` that each keep `owner` alive.
template <typename Items>
nb::typed<nb::list, typename Items::value_type> kept_list(const Items &items, nb::handle owner) {
  nb::list list;
  for (const auto &item : items) {
    nb::object object = nb::cast(item);
    if (owner.is_valid()) {
      nb::keep_alive_obj(object, owner);
    }
    list.append(object);
  }
  return nb::typed<nb::list, typename Items::value_type>(std::move(list));
}

// The values of the slots of a formula template, by slot name.
using NodeValues = std::map<std::string, pycanha::bindings::tmm::InArray<pycanha::NodeNum>>;
using NumberValues = std::map<std::string, pycanha::bindings::tmm::DoubleArray>;

// Views of `values`, valid while they are.
inline std::vector<pycanha::NodeSlot> node_slots(const NodeValues &values) {
  std::vector<pycanha::NodeSlot> slots;
  slots.reserve(values.size());
  for (const auto &[name, array] : values) {
    slots.push_back({.name = name, .values = pycanha::bindings::tmm::span_of(array)});
  }
  return slots;
}

inline std::vector<pycanha::NumberSlot> number_slots(const std::optional<NumberValues> &values) {
  std::vector<pycanha::NumberSlot> slots;
  if (!values.has_value()) {
    return slots;
  }
  slots.reserve(values->size());
  for (const auto &[name, array] : *values) {
    slots.push_back({.name = name, .values = pycanha::bindings::tmm::span_of(array)});
  }
  return slots;
}

inline void register_parameters(nb::module_ &m) {
  using pycanha::LookupTable1D;
  using pycanha::Origin;
  using pycanha::Parameters;
  using pycanha::Table;
  using pycanha::TableGeneration;
  using pycanha::TableRange;
  using pycanha::bindings::tmm::DoubleArray;
  using pycanha::bindings::tmm::span_of;

  auto to_thermal_value = [](const nb::object &value) {
    if (nb::isinstance<bool>(value)) {
      return Parameters::ThermalValue(nb::cast<bool>(value));
    }
    if (nb::isinstance<nb::int_>(value)) {
      return Parameters::ThermalValue(nb::cast<std::int64_t>(value));
    }
    if (nb::isinstance<nb::float_>(value)) {
      return Parameters::ThermalValue(nb::cast<double>(value));
    }
    if (nb::isinstance<nb::str>(value)) {
      return Parameters::ThermalValue(nb::cast<std::string>(value));
    }

    if (nb::isinstance<nb::ndarray<nb::numpy>>(value)) {
      if (nb::isinstance<nb::ndarray<nb::numpy, bool>>(value)) {
        return Parameters::ThermalValue(nb::cast<Parameters::MatrixRXb>(value));
      }
      if (nb::isinstance<nb::ndarray<nb::numpy, std::int32_t>>(value) ||
          nb::isinstance<nb::ndarray<nb::numpy, std::int64_t>>(value)) {
        return Parameters::ThermalValue(nb::cast<Parameters::MatrixRXi>(value));
      }
      return Parameters::ThermalValue(nb::cast<Parameters::MatrixRXd>(value));
    }

    throw nb::type_error("Unsupported parameter value type");
  };

  auto to_python = [](const Parameters::ThermalValue &value) {
    return std::visit(
        [](const auto &item) -> nb::object { return nb::cast(item); }, value);
  };

  nb::enum_<Origin> origin(
      m, "Origin",
      "Who wrote a formula or a table. A generator owns what it wrote under "
      "its origin: a regeneration removes or overwrites it, then writes it "
      "again. Anything added one at a time is a user formula or table. Not "
      "to be confused with solvers.Origin, where the value of a solver "
      "setting comes from.");
  origin.value("USER", Origin::user, "Added one at a time.")
      .value("CONDUCTION_BUILDER", Origin::conduction_builder,
             "The conduction builder that turns the geometry into the network.")
      .value("ETMS_READER", Origin::etms_reader,
             "The reader of geometry models in the .erg / .etms format.")
      .value("ESATAN_TMM_READER", Origin::esatan_tmm_reader,
             "The reader of thermal model input files (.d).")
      .value("STEPTAS_GMM_READER", Origin::steptas_gmm_reader,
             "The reader of geometry models in the STEP-TAS format.")
      .value("ORBITAL_LOADS", Origin::orbital_loads,
             "The writer of the loads of an orbit, as tables against time.");

  nb::enum_<TableGeneration>(m, "TableGeneration",
                             "What a generator's table write did "
                             "(Parameters.add_generated_table).")
      .value("ADDED", TableGeneration::added, "The table was added.")
      .value("OVERWRITTEN", TableGeneration::overwritten,
             "A generated table of the same name had its data replaced.")
      .value("KEPT_USER", TableGeneration::kept_user,
             "A user table of the same name exists; it stays and nothing was "
             "written.");

  nb::class_<TableRange>(
      m, "TableRange",
      "A table whose arguments went outside its x range since the last "
      "reset: when it happened first and how far the arguments went.")
      .def_ro("table", &TableRange::table, "The table's name.")
      .def_ro("first_time", &TableRange::first_time,
              "The model time of the first query outside the range; NaN when "
              "the parameters have no \"time\".")
      .def_ro("first_argument", &TableRange::first_argument,
              "The argument of that query.")
      .def_ro("min_argument", &TableRange::min_argument,
              "The smallest argument seen outside the range.")
      .def_ro("max_argument", &TableRange::max_argument,
              "The largest argument seen outside the range.")
      .def_ro("x_min", &TableRange::x_min, "The first x of the table.")
      .def_ro("x_max", &TableRange::x_max, "The last x of the table.");

  nb::class_<Table>(
      m, "Table",
      "A named 1D table of a Parameters store.\n\n"
      "Formulas call it as name(argument). A table evaluated at a parameter "
      "(usually \"time\") is looked up at every callback and its value is "
      "published as a parameter with the table's name. Parameters.table() "
      "returns a copy: later changes to the stored table are not seen.")
      .def_prop_ro("name", &Table::name, "The table's name.")
      // A copy: the table keeps the slope of every segment, so its data is
      // written only through Parameters (set_table_values, set_table_x).
      .def_prop_ro(
          "lookup_table",
          [](const Table &self) -> LookupTable1D { return self.lookup_table(); },
          "A copy of the table's data and of its interpolation and "
          "extrapolation methods. Change the stored table with "
          "Parameters.set_table_values / set_table_x, or add it again.")
      .def_prop_ro("evaluated_at", &Table::evaluated_at,
                   "The parameter the table is evaluated at, or \"\" for a "
                   "table that is only called from formulas.")
      .def_prop_ro("origin", &Table::origin, "Who wrote the table (Origin).")
      .def("evaluate", &Table::evaluate, "argument"_a,
           "The value at argument, without recording a query outside the "
           "range.")
      .def("slope", &Table::slope, "argument"_a,
           "The slope at argument: the segment slope for linear "
           "interpolation, zero for the stepped methods and for constant "
           "extrapolation.")
      .def("mean", &Table::mean, "from_"_a, "to"_a,
           "The mean of the table between two arguments, its integral over "
           "them divided by their difference, in either order (the value at "
           "from_ when they are equal), without recording a query outside "
           "the range. Outside the range it integrates what evaluate() "
           "gives. Formulas call it as name(from, to).");

  nb::class_<Parameters>(
      m, "Parameters",
      "Named parameter store for parametric studies.\n\n"
      "Stores values of type bool, int, float, str, or numpy\n"
      "array, keyed by string name, and the named tables that\n"
      "formulas call. Used with Formulas to propagate parameter\n"
      "changes to the thermal network.")
      .def(nb::init<>(), "Create an empty Parameters store.")
      .def(
          "add_parameter",
          [to_thermal_value](Parameters &self, const std::string &name,
                             const nb::object &value) {
            self.add_parameter(name, to_thermal_value(value));
          },
          "name"_a, "value"_a,
          "Add a new named parameter with the given value.")
      .def("remove_parameter", &Parameters::remove_parameter, "name"_a,
           "Remove a parameter by name.")
      .def(
          "get_parameter",
          [to_python](Parameters &self, const std::string &name) {
            return to_python(self.get_parameter(name));
          },
          "name"_a, "Get the current value of a parameter.")
      .def(
          "set_parameter",
          [to_thermal_value](Parameters &self, const std::string &name,
                             const nb::object &value) {
            self.set_parameter(name, to_thermal_value(value));
          },
          "name"_a, "value"_a, "Update the value of an existing parameter.")
      .def("rename_parameter", &Parameters::rename_parameter, "current_name"_a,
           "new_name"_a, "Rename a parameter.")
      .def("contains", &Parameters::contains, "name"_a,
           "Check whether a parameter with the given name exists.")
      .def("size", &Parameters::size, "Return the number of stored parameters.")
      .def("get_idx", &Parameters::get_idx, "name"_a,
           "Get the internal index of a parameter by name, or None.")
      .def("get_size_of_parameter", &Parameters::get_size_of_parameter,
           "name"_a, "Get the byte size of a parameter's stored value.")
      .def("is_internal_parameter", &Parameters::is_internal_parameter,
           "name"_a, "Check whether a parameter is marked as internal.")
      .def_prop_ro(
          "data",
          [to_python](Parameters &self) {
            nb::dict result;
            for (const auto &[key, value] : self.data()) {
              result[nb::cast(key)] = to_python(value);
            }
            return result;
          },
          "Dictionary of all parameter name-value pairs.")
      // ── Tables ──────────────────────────────────────────────────────
      .def("add_table", &Parameters::add_table, "name"_a, "lookup_table"_a,
           "evaluated_at"_a = std::string{},
           "Add a table that formulas call as name(argument).\n\n"
           "Tables share the parameters' name space, ignoring case. With "
           "evaluated_at (a parameter that stores a float, usually \"time\"), "
           "the table is also looked up at that parameter at every callback "
           "and the value is published as a parameter with the table's name. "
           "Raises ValueError for a refused name or argument and RuntimeError "
           "while the structure is locked (during a solve).")
      .def("add_generated_table", &Parameters::add_generated_table, "origin"_a,
           "name"_a, "lookup_table"_a, "evaluated_at"_a = std::string{},
           "Add or replace a table written by a generator (any origin but "
           "USER, which raises ValueError). A user table of the same name "
           "stays and the call logs a WARN (KEPT_USER); a generated table of "
           "the same name, of any origin, has its data and origin replaced "
           "(OVERWRITTEN). Every write is a structural change.")
      .def("remove_table", &Parameters::remove_table, "name"_a,
           "Remove a table; False when there is none. Formulas that call it "
           "are reported by the next validation.")
      .def("has_table", &Parameters::has_table, "name"_a,
           "Whether a table with this name exists.")
      .def(
          "table",
          [](const Parameters &self, const std::string &name) -> Table {
            return self.table(name);
          },
          "name"_a,
          "A copy of the table. Raises IndexError when there is no such "
          "table.")
      .def(
          "find_table",
          [](const Parameters &self, const std::string &name) -> std::optional<Table> {
            if (const Table *table = self.find_table(name)) {
              return *table;
            }
            return std::nullopt;
          },
          "name"_a, "A copy of the table, or None when there is no such table.")
      .def("table_names", &Parameters::table_names, "The names of every table.")
      .def(
          "set_table_values",
          [](Parameters &self, const std::string &name, const DoubleArray &values) {
            self.set_table_values(name, span_of(values));
          },
          "name"_a, "values"_a,
          "Overwrite the y values of a table in place. The size must not "
          "change. Not a structural change: safe in a callback during a "
          "solve, and the next lookup reads the new values.")
      .def(
          "set_table_x",
          [](Parameters &self, const std::string &name, const DoubleArray &x) {
            self.set_table_x(name, span_of(x));
          },
          "name"_a, "x"_a,
          "Overwrite the x values of a table in place. The size must not "
          "change and x must stay strictly increasing.")
      .def("update_evaluated_tables", &Parameters::update_evaluated_tables,
           "Look up every table evaluated at a parameter and publish its "
           "value.")
      .def("table_ranges", &Parameters::table_ranges,
           "The tables queried outside their range since the last reset (a "
           "solve resets them when it starts). Linear extrapolation is never "
           "reported, and a Periodic table has no outside.")
      .def("reset_table_ranges", &Parameters::reset_table_ranges,
           "Forget the queries outside the range recorded so far.");
}

inline void register_entities(nb::module_ &m) {
  using pycanha::Entity;
  using pycanha::EntityType;
  using pycanha::NodeNum;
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
      .value("GF", EntityType::gf, "One-way coupling (upstream, downstream)")
      .export_values();

  nb::class_<Entity> entity(
      m, "Entity",
      "Reference to a value in the thermal network.\n\n"
      "An Entity points to a specific node attribute (T, C, QI, etc.)\n"
      "or coupling value (GL, GR) in a ThermalNetwork. Use the static\n"
      "factory methods (Entity.make, Entity.t, Entity.gl, etc.) or\n"
      "Entity.from_string to create instances.");
  utils::def_value_eq<Entity>(entity);
  entity
      .def(
          "__hash__",
          [](const Entity &self) { return Entity::Hash{}(self); },
          "Hash consistent with ==: the network, the type and the nodes.")
      // ── Static factory methods ──────────────────────────────────────
      .def_static("make", &Entity::make, "network"_a, "type"_a,
                  "node_1"_a = Entity::invalid_node,
                  "node_2"_a = Entity::invalid_node, nb::keep_alive<0, 1>(),
                  "Create an entity from type and node numbers.")
      .def_static(
          "from_string",
          [](ThermalNetwork &network, const std::string &text) {
            return Entity::from_string(network, text);
          },
          "network"_a, "text"_a, nb::keep_alive<0, 1>(),
          "Parse an entity from string (e.g. 'T1', 'GL(1,2)').\n\n"
          "Returns None if the string cannot be parsed.")
      .def_static("from_internal_symbol", &Entity::from_internal_symbol,
                  "network"_a, "symbol"_a, nb::keep_alive<0, 1>(),
                  "Parse an entity from internal symbol format.")
      // Short-name convenience factories
      .def_static("t", &Entity::t, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a temperature entity for a node.")
      .def_static("c", &Entity::c, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a thermal capacity entity for a node.")
      .def_static("qs", &Entity::qs, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a solar heat load entity for a node.")
      .def_static("qa", &Entity::qa, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an albedo heat load entity for a node.")
      .def_static("qe", &Entity::qe, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an Earth IR heat load entity for a node.")
      .def_static("qi", &Entity::qi, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an internal heat load entity for a node.")
      .def_static("qr", &Entity::qr, "network"_a, "node"_a,
                  nb::keep_alive<0, 1>(),
                  "Create an other heat load entity for a node.")
      .def_static("gl", &Entity::gl, "network"_a, "node_1"_a, "node_2"_a,
                  nb::keep_alive<0, 1>(),
                  "Create a conductive coupling entity.")
      .def_static("gr", &Entity::gr, "network"_a, "node_1"_a, "node_2"_a,
                  nb::keep_alive<0, 1>(), "Create a radiative coupling entity.")
      .def_static("gf", &Entity::gf, "network"_a, "upstream"_a,
                  "downstream"_a, nb::keep_alive<0, 1>(),
                  "Create a one-way coupling entity; the order of the nodes "
                  "is kept.")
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
      .def_static("one_way", &Entity::one_way, "network"_a, "upstream"_a,
                  "downstream"_a, nb::keep_alive<0, 1>(),
                  "Alias for Entity.gf().")
      // ── Instance methods ────────────────────────────────────────────
      .def_prop_ro("type", &Entity::type,
                   "Entity type (EntityType enum value).")
      .def_prop_ro(
          "token", [](const Entity &self) { return std::string(self.token()); },
          "Entity type token string (e.g. 'T', 'GL').")
      .def_prop_ro("node_1", &Entity::node_1, "First node number.")
      .def_prop_ro("node_2", &Entity::node_2,
                   "Second node number (-1 for single-node entities).")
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
           "Human-readable string, e.g. 'T1', 'GL(1,2)'.")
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
  using pycanha::Origin;
  using pycanha::Parameters;
  using pycanha::ThermalNetwork;
  using PythonFunction = nb::typed<nb::callable, double()>;
  using Targets = nb::typed<nb::list, Entity>;
  using TargetsByName = nb::typed<nb::dict, std::string, Targets>;
  using TargetsByEntity = nb::typed<nb::dict, Entity, Targets>;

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

  nb::enum_<FormulaKind>(m, "FormulaKind",
                         "What a formula reads; it decides how the formula is "
                         "evaluated and whether it has derivatives.")
      .value("CONSTANT", FormulaKind::Constant, "Reads nothing: only numbers.")
      .value("PARAMETERS", FormulaKind::Parameters,
             "Reads parameters only (the time, the values of tables evaluated "
             "at a parameter and table calls included): the only kind with "
             "derivatives.")
      .value("ENTITIES", FormulaKind::Entities,
             "Reads at least one entity (temperature, capacity, load or "
             "coupling).")
      .value("CALLABLE", FormulaKind::Callable,
             "Runs a function, which may read anything: it counts as reading "
             "every entity.");

  nb::class_<Formula>(m, "Formula",
                      "A formula that sets one target entity.\n\n"
                      "Abstract base of ExpressionFormula and "
                      "CallableFormula. A Formulas collection builds the "
                      "Formula objects it returns on each call: two calls "
                      "give two objects with the same content.")
      .def_prop_ro(
          "entity", [](const Formula &self) -> Entity { return self.entity(); },
          nb::keep_alive<0, 1>(), "The target entity (a copy).")
      .def_prop_ro("kind", &Formula::kind, "What the formula reads (FormulaKind).")
      .def_prop_ro("origin", &Formula::origin,
                   "Who wrote the formula (Origin): USER for one added one at "
                   "a time, the generator's origin otherwise.")
      .def_prop_ro(
          "parameter_dependencies",
          [](const Formula &self) { return self.parameter_dependencies(); },
          "Names of the parameters the formula reads, in input order.")
      .def_prop_ro(
          "entity_dependencies",
          [](const Formula &self) { return kept_list(self.entity_dependencies(), nb::find(self)); },
          "Entities (temperatures, capacities, loads, couplings) the formula "
          "reads.")
      .def_prop_ro(
          "table_dependencies",
          [](const Formula &self) { return self.table_dependencies(); },
          "Names of the tables the formula calls.")
      .def("calculate_derivatives", &Formula::calculate_derivatives,
           "Calculate the derivatives with respect to the parameters read, at "
           "the current parameter values. Raises for a formula that reads "
           "entities.")
      .def("get_value", &Formula::get_value,
           "The value the formula gives for the current model values (a "
           "callable formula: the last value it wrote, NaN before the first "
           "apply).")
      .def("get_derivative_values", &derivative_values_to_object,
           "The derivatives with respect to parameter_dependencies, in that "
           "order. A formula that reads only parameters calculates them on "
           "the first request, at the current parameter values, unless "
           "calculate_derivatives() was called; a formula that reads entities "
           "gives an empty list and a callable formula None.")
      .def(
          "clone",
          [](const Formula &self) -> std::shared_ptr<Formula> {
            if (const auto *callable = dynamic_cast<const CallableFormula *>(&self)) {
              if (const auto *function = python_function(*callable)) {
                return std::make_shared<CallableFormula>(
                    callable->entity(),
                    PythonFormulaFunction(function->function(), nullptr, function->target()));
              }
            }
            return std::shared_ptr<Formula>(self.clone());
          },
          nb::keep_alive<0, 1>(), "Create an independent copy of this formula.");

  nb::class_<ExpressionFormula, Formula>(
      m, "ExpressionFormula",
      "Formula that evaluates an expression of numbers, parameters, table "
      "calls and, when given a network, entities.")
      .def(
          "__init__",
          [](ExpressionFormula *self, const Entity &entity, double value) {
            new (self) ExpressionFormula(entity, value);
          },
          "entity"_a, "value"_a, "Create a formula of a constant value.")
      .def(
          "__init__",
          [](ExpressionFormula *self, const Entity &entity, Parameters &parameters,
             const std::string &expression) {
            new (self) ExpressionFormula(entity, parameters, expression);
          },
          "entity"_a, "parameters"_a, "expression"_a, nb::keep_alive<1, 3>(),
          "Create an expression formula of parameters and tables. Raises "
          "ValueError for an expression that does not parse, reads an unknown "
          "name or calls an unknown function.")
      .def(
          "__init__",
          [](ExpressionFormula *self, const Entity &entity, Parameters &parameters,
             const std::string &expression, ThermalNetwork &network) {
            new (self) ExpressionFormula(entity, parameters, expression, &network);
          },
          "entity"_a, "parameters"_a, "expression"_a, "network"_a,
          nb::keep_alive<1, 3>(), nb::keep_alive<1, 5>(),
          "Create an expression formula that may also read entities of "
          "network.")
      .def_prop_ro("expression", &ExpressionFormula::expression,
                   "The expression, printed from the formula's shape and "
                   "numbers.");

  nb::class_<CallableFormula, Formula>(
      m, "CallableFormula",
      "Formula that calls a function and writes the value it returns to the "
      "target.\n\n"
      "What the function reads cannot be known, so it counts as reading "
      "every entity: every formula added after it may depend on it. It lists "
      "no dependencies and has no derivatives.")
      .def(
          "__init__",
          [](CallableFormula *self, const Entity &entity, const PythonFunction &function) {
            new (self) CallableFormula(
                entity, PythonFormulaFunction(function, nullptr, entity.string_representation()));
          },
          "entity"_a, "function"_a,
          "Create a formula that calls function() (no arguments, returns a "
          "float).")
      .def_prop_ro(
          "function",
          [](const CallableFormula &self) -> nb::object {
            if (const auto *function = python_function(self);
                function != nullptr && function->function() != nullptr) {
              return nb::borrow(function->function());
            }
            return nb::none();
          },
          "The Python function, or None for a function set in C++.");

  nb::class_<FormulaDependencies>(
      m, "FormulaDependencies",
      "The targets of the formulas grouped by what they read, as built by "
      "Formulas.dependencies(). Each list keeps insertion order.")
      .def_prop_ro(
          "parameters",
          [](const FormulaDependencies &self) {
            const nb::object owner = nb::find(self);
            nb::dict result;
            for (const auto &[name, targets] : self.parameters) {
              result[nb::cast(name)] = kept_list(targets, owner);
            }
            return TargetsByName(std::move(result));
          },
          "Parameter name -> targets of the formulas that read it.")
      .def_prop_ro(
          "entities",
          [](const FormulaDependencies &self) {
            const nb::object owner = nb::find(self);
            nb::dict result;
            for (const auto &[entity, targets] : self.entities) {
              nb::object key = nb::cast(entity);
              if (owner.is_valid()) {
                nb::keep_alive_obj(key, owner);
              }
              result[key] = kept_list(targets, owner);
            }
            return TargetsByEntity(std::move(result));
          },
          "Entity -> targets of the formulas that read it.")
      .def_prop_ro(
          "tables",
          [](const FormulaDependencies &self) {
            const nb::object owner = nb::find(self);
            nb::dict result;
            for (const auto &[name, targets] : self.tables) {
              result[nb::cast(name)] = kept_list(targets, owner);
            }
            return TargetsByName(std::move(result));
          },
          "Table name, as written in the formulas -> targets of the "
          "formulas that call it.");

  nb::class_<GeneratedFormula>(m, "GeneratedFormula",
                               "One formula a generator writes: the target and "
                               "the expression.")
      .def(
          "__init__",
          [](GeneratedFormula *self, const Entity &target, std::string expression) {
            new (self) GeneratedFormula{target, std::move(expression)};
          },
          "target"_a, "expression"_a, "A formula for target.")
      .def_rw("target", &GeneratedFormula::target, "The target entity.")
      .def_rw("expression", &GeneratedFormula::expression, "The expression.");

  nb::class_<FailedFormula>(m, "FailedFormula",
                            "A generated formula that was not added, and why.")
      .def_ro("target", &FailedFormula::target, "The target entity.")
      .def_ro("message", &FailedFormula::message, "Why it was refused.");

  nb::class_<GenerationReport>(m, "GenerationReport",
                               "What Formulas.add_generated_formulas did with "
                               "each formula it was given.")
      .def_ro("added", &GenerationReport::added,
              "Added where the target had no formula.")
      .def_ro("replaced", &GenerationReport::replaced,
              "Added in place of a generated formula (of any origin) on the "
              "same target, which was removed.")
      .def_ro("kept_user", &GenerationReport::kept_user,
              "Not added because the target already had a user formula, which "
              "stays.")
      .def_prop_ro(
          "failed",
          [](const GenerationReport &self) { return kept_list(self.failed, nb::find(self)); },
          "Not added because the expression was refused or reads an entity "
          "that does not exist; a formula already on the target stays.");

  nb::class_<FormulaTemplate>(
      m, "FormulaTemplate",
      "A formula written once for many formulas, with named slots: {a} inside "
      "an entity (T{a}, GL({a},{b})) takes a node number, {g} on its own a "
      "number. The target must be one entity, e.g. target \"GL({a},{b})\" "
      "with expression \"{g} * k_al((T{a} + T{b}) / 2)\". Every formula of a "
      "template has the same shape: it is parsed once.")
      .def(
          "__init__",
          [](FormulaTemplate *self, std::string target, std::string expression) {
            new (self) FormulaTemplate{std::move(target), std::move(expression)};
          },
          "target"_a, "expression"_a, "A template of target = expression.")
      .def_rw("target", &FormulaTemplate::target, "The target, with slots.")
      .def_rw("expression", &FormulaTemplate::expression,
              "The expression, with slots.");

  nb::class_<Formulas>(
      m, "Formulas",
      "The formulas of a model, in insertion order, at most one per target.\n\n"
      "Formulas run in insertion order, so a formula may read what an earlier "
      "one set. During a solve the model applies them at every callback, "
      "after updating the time and the tables evaluated at a parameter and "
      "before the user callbacks. They are compiled into one program, again "
      "only when a formula, a parameter or table, a node or a coupling was "
      "added or removed.",
      nb::type_slots(formulas_gc_slots))
      .def(nb::init<>(), "Create an empty Formulas collection.")
      .def(nb::init<std::shared_ptr<ThermalNetwork>,
                    std::shared_ptr<Parameters>>(),
           "network"_a, "parameters"_a,
           "Create a Formulas collection with associated network and "
           "parameters.")
      .def("associate", &Formulas::associate, "network"_a, "parameters"_a,
           "Associate this collection with a network and parameters store.")
      .def_rw("active", &Formulas::active,
              "Whether apply_formulas() runs the formulas. When False only the "
              "tables evaluated at a parameter are updated. May change at any "
              "time, also in a callback during a solve.")
      .def_rw("debug_formulas", &Formulas::debug_formulas,
              "Apply the formulas one at a time and log each target and value "
              "at INFO. Slower; meant for tracing.")
      .def(
          "create_formula",
          [](Formulas &self, const Entity &entity, const std::string &formula_string) {
            return self.create_formula(entity, formula_string);
          },
          "entity"_a, "formula_string"_a, nb::keep_alive<0, 1>(),
          "Parse the expression and build its formula, without adding it.")
      .def(
          "add_formula",
          [](Formulas &self, const Entity &entity, double value) {
            self.add_formula(entity, value);
          },
          "entity"_a, "value"_a,
          "Add a formula of a constant value. Raises ValueError when the "
          "target already has a formula.")
      .def(
          "add_formula",
          [](Formulas &self, std::string_view entity, double value) {
            self.add_formula(entity, value);
          },
          "entity"_a, "value"_a,
          "Add a formula of a constant value to a target written as text "
          "('QI1', 'GL(1,2)').")
      .def(
          "add_formula",
          [](Formulas &self, const Entity &entity, const std::string &formula_string) {
            self.add_formula(entity, formula_string);
          },
          "entity"_a, "formula_string"_a,
          "Add a formula from an expression. Raises ValueError when the "
          "target already has a formula, or for an expression that is "
          "refused.")
      .def(
          "add_formula",
          [](Formulas &self, std::string_view entity, const std::string &formula_string) {
            self.add_formula(entity, formula_string);
          },
          "entity"_a, "formula_string"_a,
          "Add a formula from an expression to a target written as text.")
      .def(
          "add_formula",
          [](Formulas &self, const Formula &formula) {
            const auto *callable = dynamic_cast<const CallableFormula *>(&formula);
            const auto *function = callable != nullptr ? python_function(*callable) : nullptr;
            if (function == nullptr) {
              self.add_formula(formula);
              return;
            }
            // The copy the collection stores is listed for it (the GC hooks).
            self.add_callable_formula(
                formula.entity(),
                PythonFormulaFunction(function->function(), &self, function->target()));
          },
          "formula"_a,
          "Add a copy of a formula, as a user formula. Raises ValueError when "
          "the target already has a formula.")
      .def(
          "add_callable_formula",
          [](Formulas &self, const Entity &entity, const PythonFunction &function) {
            self.add_callable_formula(
                entity, PythonFormulaFunction(function, &self, entity.string_representation()));
          },
          "entity"_a, "function"_a,
          "Add a formula that calls function() (no arguments, returns a float) "
          "at its position in the insertion order and writes the value to the "
          "target. It counts as reading every entity, so every formula added "
          "after it may depend on it: add it after the formulas that do not "
          "need its result.")
      .def(
          "add_callable_formula",
          [](Formulas &self, std::string_view entity, const PythonFunction &function) {
            self.add_callable_formula(
                entity, PythonFormulaFunction(function, &self, std::string(entity)));
          },
          "entity"_a, "function"_a,
          "Add a callable formula to a target written as text.")
      .def(
          "add_formulas",
          [](Formulas &self, const FormulaTemplate &formula_template, const NodeValues &nodes,
             const std::optional<NumberValues> &numbers) {
            const auto node_values = node_slots(nodes);
            const auto number_values = number_slots(numbers);
            self.add_formulas(formula_template, node_values, number_values);
          },
          "template"_a, "nodes"_a, "numbers"_a = nb::none(),
          "Add one user formula per slot value, all of the template's shape. "
          "nodes maps each node slot of the template to its node numbers, "
          "numbers each number slot to its values; all of the same length. "
          "Every formula is checked first: on a problem (a target that already "
          "has a formula or appears twice, an entity read that does not exist) "
          "nothing is added. Raises ValueError, also for a malformed call.")
      .def(
          "add_generated_formulas",
          [](Formulas &self, Origin origin, const std::vector<GeneratedFormula> &formulas) {
            return self.add_generated_formulas(origin, formulas);
          },
          "origin"_a, "formulas"_a, nb::keep_alive<0, 1>(),
          "Add the formulas a generator writes, in order, with their origin "
          "(any but USER, which raises ValueError). On a target that already "
          "has a formula, a user formula stays and the generated one is "
          "dropped; a generated formula, of any origin, is replaced and the "
          "new one goes to the end of the list. A refused formula is skipped "
          "and reported.")
      .def(
          "add_generated_formulas",
          [](Formulas &self, Origin origin, const FormulaTemplate &formula_template,
             const NodeValues &nodes, const std::optional<NumberValues> &numbers) {
            const auto node_values = node_slots(nodes);
            const auto number_values = number_slots(numbers);
            return self.add_generated_formulas(origin, formula_template, node_values,
                                               number_values);
          },
          "origin"_a, "template"_a, "nodes"_a, "numbers"_a = nb::none(), nb::keep_alive<0, 1>(),
          "The same, for one formula per slot value of a template (see "
          "add_formulas). A malformed call raises ValueError and adds nothing.")
      .def("remove_formulas", &Formulas::remove_formulas, "origin"_a,
           "Remove every formula of origin in one pass and return how many. A "
           "regeneration calls it before writing its formulas again.")
      .def("remove_formula",
           static_cast<bool (Formulas::*)(const Entity &) noexcept>(
               &Formulas::remove_formula),
           "entity"_a, "Remove the formula of a target; False when it has none.")
      .def("remove_formula",
           static_cast<bool (Formulas::*)(std::string_view) noexcept>(
               &Formulas::remove_formula),
           "entity"_a, "Remove the formula of a target written as text.")
      .def("move_formula",
           static_cast<bool (Formulas::*)(const Entity &, const Entity &)>(
               &Formulas::move_formula),
           "target"_a, "before"_a,
           "Move the formula of target to just before the formula of before in "
           "the insertion order. False, and nothing moves, when either has no "
           "formula. Goes through the whole list once.")
      .def("move_formula",
           static_cast<bool (Formulas::*)(std::string_view, std::string_view)>(
               &Formulas::move_formula),
           "target"_a, "before"_a, "The same, for targets written as text.")
      .def("move_formula_to_end",
           static_cast<bool (Formulas::*)(const Entity &)>(&Formulas::move_formula_to_end),
           "target"_a, "Move the formula of target to the end of the order.")
      .def("move_formula_to_end",
           static_cast<bool (Formulas::*)(std::string_view)>(&Formulas::move_formula_to_end),
           "target"_a, "The same, for a target written as text.")
      .def("contains",
           static_cast<bool (Formulas::*)(const Entity &) const noexcept>(
               &Formulas::contains),
           "entity"_a, "Whether the target has a formula.")
      .def("contains",
           static_cast<bool (Formulas::*)(std::string_view) const>(&Formulas::contains),
           "entity"_a, "Whether the target written as text has a formula.")
      .def(
          "find",
          [](const Formulas &self, const Entity &entity) {
            return optional_formula(self.find(entity));
          },
          "entity"_a, nb::keep_alive<0, 1>(),
          "The formula of a target, built for this call, or None.")
      .def(
          "find",
          [](const Formulas &self, std::string_view entity) {
            return optional_formula(self.find(entity));
          },
          "entity"_a, nb::keep_alive<0, 1>(),
          "The formula of a target written as text, or None.")
      .def("__len__", &Formulas::size, "The number of formulas.")
      .def("size", &Formulas::size, "The number of formulas.")
      .def("validate_for_execution", &Formulas::validate_for_execution,
           "Check that every formula's target, inputs and called tables "
           "exist. Raises RuntimeError naming the broken formulas.")
      .def("compile_formulas", &Formulas::compile_formulas,
           "Build the program that evaluates every formula, validating first "
           "when needed. Does nothing while the compiled state is current.")
      .def("apply_formulas", &Formulas::apply_formulas,
           "Publish the tables evaluated at a parameter, then, while active, "
           "compile if anything changed and run the formulas.")
      .def("calculate_derivatives", &Formulas::calculate_derivatives,
           "Build the derivatives of every formula that reads only "
           "parameters, so that one without derivatives is reported now. The "
           "formulas formulas() and find() return give their derivatives at "
           "the current parameter values (get_derivative_values).")
      .def("lock_parameters_for_execution",
           &Formulas::lock_parameters_for_execution,
           "Lock parameters to prevent structural changes during solve.")
      .def("unlock_parameters", &Formulas::unlock_parameters,
           "Unlock parameters after solve completes.")
      .def("is_validation_current", &Formulas::is_validation_current,
           "Whether nothing the formulas point into changed since the last "
           "validation.")
      .def("is_compiled_current", &Formulas::is_compiled_current,
           "Whether nothing the formulas point into changed since the last "
           "compile.")
      .def("dependencies", &Formulas::dependencies, nb::keep_alive<0, 1>(),
           "The targets of the formulas grouped by the parameters, entities "
           "and tables they read, built by one pass over the formulas.")
      .def_prop_ro(
          "parameters_with_derivatives",
          [](Formulas &self) -> DerivativeParameterRegistry & {
            return self.parameters_with_derivatives();
          },
          nb::rv_policy::reference_internal,
          "Ordered registry of derivative-parameter names.")
      .def_prop_ro(
          "formulas",
          [](const Formulas &self) {
            const nb::object owner = nb::find(self);
            nb::list collection;
            for (const auto &formula : self.formulas()) {
              nb::object object = nb::cast(formula);
              if (owner.is_valid()) {
                nb::keep_alive_obj(object, owner);
              }
              collection.append(object);
            }
            return nb::typed<nb::list, Formula>(std::move(collection));
          },
          "Every formula in insertion order, each built for this call.");
}

} // namespace pycanha::bindings::parameters
