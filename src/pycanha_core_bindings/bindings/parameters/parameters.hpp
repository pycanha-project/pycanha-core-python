#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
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

#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::parameters {

// Before every other module: Origin is the type of default arguments there,
// and nanobind converts a default to Python when the function is defined.
inline void register_origin(nb::module_ &m) {
  using pycanha::Origin;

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
             "Anyone may write it.");
}

inline void register_parameters(nb::module_ &m) {
  using pycanha::Parameters;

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

  nb::class_<Parameters>(
      m, "Parameters",
      "Named parameter store for parametric studies.\n\n"
      "Stores values of type bool, int, float, str, or numpy\n"
      "array, keyed by string name. Used with Formulas to\n"
      "propagate parameter changes to the thermal network.")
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
          "Dictionary of all parameter name-value pairs.");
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
          "Parse an entity from string (e.g. 'T1', 'GL(1,2)').\n\n"
          "Returns None if the string cannot be parsed.")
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

inline void register_formulas(nb::module_ &m) {
  using pycanha::DerivativeParameterRegistry;
  using pycanha::Entity;
  using pycanha::ExpressionFormula;
  using pycanha::Formula;
  using pycanha::FormulaKind;
  using pycanha::Formulas;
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
          "parameter_dependencies; None for a formula without derivatives.")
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

  nb::class_<Formulas>(
      m, "Formulas",
      "The formulas of a model, in insertion order.\n\n"
      "apply_formulas() propagates parameter changes to the network. A "
      "solver's initialize() compiles the formulas and its solve() applies "
      "them before every linear solve.\n\n"
      "Formulas written the same way apart from their numbers and node "
      "numbers are stored together, each with only its own numbers; a Formula "
      "object is built each time one is asked for, and holds no state of the "
      "collection.")
      .def(nb::init<>(), "Create an empty Formulas collection.")
      .def(nb::init<std::shared_ptr<ThermalNetwork>,
                    std::shared_ptr<Parameters>>(),
           "network"_a, "parameters"_a,
           "Create a Formulas collection with associated network and "
           "parameters.")
      .def("associate", &Formulas::associate, "network"_a, "parameters"_a,
           "Associate this collection with a network and parameters store.")
      .def_prop_ro("network", &Formulas::network, "The associated network, or None.")
      .def_prop_ro("parameters", &Formulas::parameters,
                   "The associated parameters, or None.")
      .def("create_formula", &Formulas::create_formula, "entity"_a,
           "formula_string"_a, nb::keep_alive<0, 1>(),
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
      .def("add_formula",
           nb::overload_cast<const Formula &>(&Formulas::add_formula), "formula"_a,
           "Add a copy of a formula. Whatever its origin, the copy is a user "
           "formula.")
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
           "Evaluate the formulas and write their targets, compiling them "
           "first when they changed. Inside a solve nothing compiles: a stale "
           "program raises ModelChangedError.")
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
      .def("__len__", &Formulas::size)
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
