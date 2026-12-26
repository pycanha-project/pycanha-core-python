#pragma once

#include <functional>
#include <initializer_list>
#include <memory>
#include <string>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings/parameters/callables.hpp"
#include "bindings/solvers/registry.hpp"
#include "bindings/tmm/bulk.hpp"
#include "bindings/tmm/couplings.hpp"
#include "bindings/tmm/thermalnetwork.hpp"
#include "bindings/utils/logger.hpp"
#include "bindings/utils/ownership.hpp"
#include "bindings/utils/value_eq.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/io/esatan.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

inline void register_thermal_data(nb::module_ &m) {
  using pycanha::DataModelStore;
  using pycanha::DataTableStore;
  using pycanha::ThermalData;
  using pycanha::ThermalNetwork;

  nb::class_<ThermalData>(
      m, "ThermalData",
      "Storage for simulation data models and auxiliary lookup tables.")
      .def(nb::init<>(), "Create an empty ThermalData store.")
      .def(nb::init<std::shared_ptr<ThermalNetwork>>(), "network"_a,
           "Create a ThermalData store associated with a network.")
      .def("associate", &ThermalData::associate, "network"_a,
           "Associate this ThermalData with a ThermalNetwork.")
      .def_prop_ro("network_ptr", &ThermalData::network_ptr,
                   "Shared pointer to the associated ThermalNetwork.")
      .def_prop_ro(
          "network",
          [](ThermalData &self) -> ThermalNetwork & { return *self.network(); },
          nb::rv_policy::reference_internal,
          "Reference to the associated ThermalNetwork.")
      .def_prop_ro("size", &ThermalData::size,
                   "Total number of stored data objects.")
      .def_prop_ro(
          "tables",
          [](ThermalData &self) -> DataTableStore & { return self.tables(); },
          nb::rv_policy::reference_internal,
          "Reference to the lookup-table store.")
      .def_prop_ro(
          "models",
          [](ThermalData &self) -> DataModelStore & { return self.models(); },
          nb::rv_policy::reference_internal,
          "Reference to the transient output model store.");
}

inline void register_entities_helper(nb::module_ &m) {
  using pycanha::EntitiesHelper;
  const char *one_node_doc = "The same for a node of a submodel, given by its id.";

  nb::class_<EntitiesHelper>(
      m, "EntitiesHelper",
      "Structured helper for constructing thermal entities\n"
      "without manually passing the network.")
      .def("attribute",
           nb::overload_cast<std::string_view, NodeNum>(
               &EntitiesHelper::attribute, nb::const_),
           "token"_a, "node_num"_a, nb::keep_alive<0, 1>(),
           "Create an entity from an attribute token and node number.")
      .def("temperature",
           nb::overload_cast<NodeNum>(&EntitiesHelper::temperature, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create a temperature entity for a node.")
      .def("capacity",
           nb::overload_cast<NodeNum>(&EntitiesHelper::capacity, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create a thermal-capacity entity for a node.")
      .def("solar_heat",
           nb::overload_cast<NodeNum>(&EntitiesHelper::solar_heat, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create a solar-heat entity for a node.")
      .def("albedo_heat",
           nb::overload_cast<NodeNum>(&EntitiesHelper::albedo_heat, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create an albedo-heat entity for a node.")
      .def("earth_ir",
           nb::overload_cast<NodeNum>(&EntitiesHelper::earth_ir, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create an Earth-IR entity for a node.")
      .def("internal_heat",
           nb::overload_cast<NodeNum>(&EntitiesHelper::internal_heat, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create an internal-heat entity for a node.")
      .def("other_heat",
           nb::overload_cast<NodeNum>(&EntitiesHelper::other_heat, nb::const_),
           "node_num"_a, nb::keep_alive<0, 1>(),
           "Create an other-heat entity for a node.")
      .def("conductive_coupling",
           nb::overload_cast<NodeNum, NodeNum>(
               &EntitiesHelper::conductive_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, nb::keep_alive<0, 1>(),
           "Create a conductive-coupling entity.")
      .def("radiative_coupling",
           nb::overload_cast<NodeNum, NodeNum>(
               &EntitiesHelper::radiative_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, nb::keep_alive<0, 1>(),
           "Create a radiative-coupling entity.")
      .def("attribute",
           nb::overload_cast<std::string_view, NodeNum, SubmodelId>(
               &EntitiesHelper::attribute, nb::const_),
           "token"_a, "node_num"_a, nb::kw_only(), "submodel"_a,
           nb::keep_alive<0, 1>(), one_node_doc)
      .def("temperature",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::temperature, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("capacity",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::capacity, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("solar_heat",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::solar_heat, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("albedo_heat",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::albedo_heat, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("earth_ir",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::earth_ir, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("internal_heat",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::internal_heat, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("other_heat",
           nb::overload_cast<NodeNum, SubmodelId>(&EntitiesHelper::other_heat, nb::const_),
           "node_num"_a, nb::kw_only(), "submodel"_a, nb::keep_alive<0, 1>(),
           one_node_doc)
      .def("conductive_coupling",
           nb::overload_cast<NodeNum, NodeNum, SubmodelId, SubmodelId>(
               &EntitiesHelper::conductive_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, nb::keep_alive<0, 1>(), coupling_sm_doc)
      .def("radiative_coupling",
           nb::overload_cast<NodeNum, NodeNum, SubmodelId, SubmodelId>(
               &EntitiesHelper::radiative_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, nb::kw_only(), "submodel_1"_a,
           "submodel_2"_a, nb::keep_alive<0, 1>(), coupling_sm_doc);
}

// Report and release what a model holds (see ownership.hpp): the functions of
// its callbacks and callable formulas. A Formulas made in Python is reported
// itself, and reports its functions.
inline int visit_tmm(pycanha::ThermalMathematicalModel &model, visitproc visit, void *arg) {
  using FunctionCaster = nb::detail::type_caster<std::function<void()>>;
  for (const std::function<void()> *slot :
       {&model.python_extern_callback_solver_loop,
        &model.python_extern_callback_transient_time_change,
        &model.python_extern_callback_transient_after_timestep}) {
    if (const auto *wrapper = slot->target<FunctionCaster::pyfunc_wrapper_t>()) {
      Py_VISIT(wrapper->f);
    }
  }
  if (PyObject *formulas = utils::python_object_of(model.formulas_ptr()); formulas != nullptr) {
    Py_VISIT(formulas);
    return 0;
  }
  return parameters::visit_functions(model.formulas(), visit, arg);
}

inline void clear_tmm(pycanha::ThermalMathematicalModel &model) {
  model.python_extern_callback_solver_loop = []() {};
  model.python_extern_callback_transient_time_change = []() {};
  model.python_extern_callback_transient_after_timestep = []() {};
  if (utils::python_object_of(model.formulas_ptr()) == nullptr) {
    parameters::clear_functions(model.formulas());
  }
}

inline PyType_Slot tmm_gc_slots[] = {
    {Py_tp_traverse,
     reinterpret_cast<void *>(utils::traverse<pycanha::ThermalMathematicalModel, visit_tmm>)},
    {Py_tp_clear,
     reinterpret_cast<void *>(utils::clear<pycanha::ThermalMathematicalModel, clear_tmm>)},
    {0, nullptr}};

// The same for a ThermalModel: its callbacks, and either the
// ThermalMathematicalModel it was given, a Python object, or what the one it
// made holds.
inline int visit_thermal_model(pycanha::ThermalModel &model, visitproc visit, void *arg) {
  if (const int result = solvers::visit_callbacks(model.callbacks(), visit, arg); result != 0) {
    return result;
  }
  if (PyObject *tmm = utils::python_object_of(model.solvers().tmm_ptr()); tmm != nullptr) {
    Py_VISIT(tmm);
    return 0;
  }
  return visit_tmm(model.tmm(), visit, arg);
}

inline void clear_thermal_model(pycanha::ThermalModel &model) {
  solvers::clear_callbacks(model.callbacks());
  if (utils::python_object_of(model.solvers().tmm_ptr()) == nullptr) {
    clear_tmm(model.tmm());
  }
}

inline PyType_Slot thermal_model_gc_slots[] = {
    {Py_tp_traverse,
     reinterpret_cast<void *>(utils::traverse<pycanha::ThermalModel, visit_thermal_model>)},
    {Py_tp_clear,
     reinterpret_cast<void *>(utils::clear<pycanha::ThermalModel, clear_thermal_model>)},
    {0, nullptr}};

// Record who owns the parts of a new model.
inline void record_tmm(nb::handle self) {
  auto &model = *nb::inst_ptr<pycanha::ThermalMathematicalModel>(self);
  if (utils::python_object_of(model.formulas_ptr()) == nullptr) {
    utils::owners().add(self, {&model.formulas()});
  }
}

inline void record_thermal_model(nb::handle self) {
  auto &model = *nb::inst_ptr<pycanha::ThermalModel>(self);
  utils::thermal_models().add(self, {&model.tmm()});
  if (utils::python_object_of(model.solvers().tmm_ptr()) == nullptr) {
    utils::owners().add(self, {&model.callbacks(), &model.tmm(), &model.formulas()});
  } else {
    utils::owners().add(self, {&model.callbacks()});
  }
}

// A copy owns itself: Python has the only reference to it.
inline void record_tmm_copy(nb::handle copy) {
  utils::owners().add(copy, {nb::inst_ptr<pycanha::ThermalMathematicalModel>(copy)});
  record_tmm(copy);
}

inline void record_thermal_model_copy(nb::handle copy) {
  utils::owners().add(copy, {nb::inst_ptr<pycanha::ThermalModel>(copy)});
  record_thermal_model(copy);
}

inline void register_thermal_model(nb::module_ &m) {
  using pycanha::CallbackRegistry;
  using pycanha::Formulas;
  using pycanha::Parameters;
  using pycanha::ThermalData;
  using pycanha::ThermalMathematicalModel;
  using pycanha::ThermalModel;
  using pycanha::solvers::SolverRegistry;
  using pycanha::gmm::GeometryModel;

  nb::class_<ThermalModel> cls(
      m, "ThermalModel",
      "Top-level owner for the thermal model workflow.\n\n"
      "Owns the thermal model, geometry model, parameters,\n"
      "formulas, thermal data, solvers, and callbacks.",
      nb::type_slots(thermal_model_gc_slots));
  cls.def(nb::init<const std::string &>(), "model_name"_a,
           nb::call_policy<utils::RecordSelf<record_thermal_model>>(),
           "Create a ThermalModel with default-owned subsystems.")
      .def(nb::init<std::string, std::shared_ptr<ThermalMathematicalModel>,
                    std::shared_ptr<GeometryModel>>(),
           "model_name"_a, "tmm"_a, "gmm"_a,
           nb::call_policy<utils::RecordSelf<record_thermal_model>>(),
           "Create a ThermalModel from existing TMM and GMM instances.")
      .def_prop_ro(
          "name",
          [](const ThermalModel &self) -> const std::string & {
            return self.name();
          },
          nb::rv_policy::reference_internal, "Model name.")
      .def_prop_ro(
          "tmm",
          [](ThermalModel &self) -> ThermalMathematicalModel & {
            return self.tmm();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned ThermalMathematicalModel.")
      .def_prop_ro(
          "gmm",
          [](ThermalModel &self) -> GeometryModel & { return self.gmm(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned GeometryModel.")
      .def_prop_ro(
          "parameters",
          [](ThermalModel &self) -> Parameters & { return self.parameters(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned Parameters store.")
      .def_prop_ro(
          "formulas",
          [](ThermalModel &self) -> Formulas & { return self.formulas(); },
          nb::rv_policy::reference, nb::call_policy<utils::KeepOwner<Formulas>>(),
          "Reference to the owned Formulas collection.")
      .def_prop_ro(
          "thermal_data",
          [](ThermalModel &self) -> ThermalData & {
            return self.thermal_data();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned ThermalData store.")
      .def_prop_ro(
          "solvers",
          [](ThermalModel &self) -> SolverRegistry & { return self.solvers(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned SolverRegistry.")
      .def_prop_ro(
          "callbacks",
          [](ThermalModel &self) -> CallbackRegistry & {
            return self.callbacks();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned CallbackRegistry.")
      .def("build_tmm_from_gmm", &ThermalModel::build_tmm_from_gmm,
           "options"_a = pycanha::conduction::TmmBuildOptions{}, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Populate the tmm from the gmm: one node per ACTIVE face that "
           "carries a node number - active meaning it takes part in "
           "conduction, radiation or both - plus the in-plane and "
           "through-thickness conductors the conductively active ones imply. "
           "Capacities are exact for the geometry; nothing is triangulated "
           "unless an item is cut. The node area is not set: see "
           "pycanha_core.conduction.assign_node_areas. Returns a "
           "TmmBuildReport.\n\n"
           "A tmm that already holds nodes or conductive couplings is rebuilt: "
           "the nodes, conductive couplings and formulas the builder made "
           "before and no longer makes go, and the new ones come in; "
           "everything of the user, of a file or of another generator stays. A "
           "node the builder makes again keeps its type and temperature. Its "
           "capacity and position, and the couplings the builder makes again, "
           "take the builder's values unless the user or a file gave them. "
           "options.existing says otherwise, and what to do with the couplings "
           "and formulas of the user or a file that use what the builder no "
           "longer makes, and with node numbers they also made: by default "
           "both raise ValueError, listing them, and nothing is written.\n\n"
           "When the same nodes and couplings result (another size, thickness "
           "or material on the same mesh) only values are written, in place, "
           "and a solver initialised before solves again without initialize(); "
           "see TmmBuildReport.existing.in_place and Solver.is_initialized(). A "
           "formula of the user on something the builder writes stays, and runs "
           "again at the start of the next solve. A RadiativeRetracer reads the "
           "geometry when it is made: after a change of shape, position or "
           "optical properties, make a new one.");
  bind_flatten_and_copy<record_thermal_model_copy>(cls);
  cls.def("copy", &ThermalModel::copy, "new_name"_a = nb::none(),
          "with_thermal_data"_a = false,
          nb::call_policy<utils::RecordCopy<record_thermal_model_copy>>(),
          "An independent copy of the model and its geometry, see "
          "ThermalMathematicalModel.copy(). Every object and material of the "
          "geometry is copied; items that share a material share its copy. The "
          "copy has no solvers and no callbacks.");
}

// The bulk coupling calls of a model: add_couplings of one of its coupling
// containers, for int64 and int32 numbers, with and without submodels. The
// int64 overloads come first, see bind_bulk_couplings.
template <auto Container, typename Number>
void bind_model_couplings_of(nb::class_<pycanha::ThermalMathematicalModel> &cls,
                             const char *name) {
  using pycanha::ThermalMathematicalModel;
  cls.def(
         name,
         [](ThermalMathematicalModel &self, const InArray<Number> &node_1,
            const InArray<Number> &node_2, const DoubleArray &values, CouplingMerge merge,
            Origin source) {
           return (self.*Container)().add_couplings(span_of(node_1), span_of(node_2),
                                                    span_of(values), merge, source);
         },
         "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
         nb::kw_only(), "source"_a = Origin::user, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          name,
          [](ThermalMathematicalModel &self, const InArray<Number> &node_1,
             const InArray<Number> &node_2, const DoubleArray &values, CouplingMerge merge,
             const SubmodelArg &submodel_1, const SubmodelArg &submodel_2, Origin source) {
            return with_submodels(submodel_1, submodel_2, node_1.shape(0),
                                  [&](const auto &ids_1, const auto &ids_2) {
                                    return (self.*Container)().add_couplings(
                                        span_of(node_1), span_of(node_2), span_of(values),
                                        merge, ids_1, ids_2, source);
                                  });
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::kw_only(), "submodel_1"_a, "submodel_2"_a, "source"_a = Origin::user,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_sm_doc);
}

inline void register_thermal_mathematical_model(nb::module_ &m) {
  using pycanha::ConductiveCouplings;
  using pycanha::Coupling;
  using pycanha::EntitiesHelper;
  using pycanha::ESATANReader;
  using pycanha::Formulas;
  using pycanha::Index;
  using pycanha::Node;
  using pycanha::Nodes;
  using pycanha::Parameters;
  using pycanha::RadiativeCouplings;
  using pycanha::ThermalData;
  using pycanha::ThermalMathematicalModel;
  using pycanha::ThermalNetwork;
  using pycanha::solvers::SolverRegistry;

  register_entities_helper(m);

  using pycanha::ModelStatus;
  nb::class_<ModelStatus> status(
      m, "ModelStatus",
      "The counters of what solvers and compiled formulas are built on, as "
      "ThermalMathematicalModel.status() gives them.\n\n"
      "A counter grows when its part changes and never goes back. New values "
      "(of couplings, capacities, temperatures, loads or parameters) move "
      "none. Two equal statuses of one model therefore mean that everything "
      "built on the first still holds.");
  status
      .def_ro("structure", &ModelStatus::structure,
              "The StructureVersions of the nodes and the stored couplings.")
      .def_ro("formulas", &ModelStatus::formulas,
              "The formulas added, removed or moved (see "
              "Formulas.structure_version()).")
      .def_ro("parameters", &ModelStatus::parameters,
              "The parameters and tables added, removed or resized (see "
              "Parameters.get_structure_version()).");
  utils::def_value_eq<ModelStatus>(status);

  nb::class_<ESATANReader>(m, "ESATANReader",
                           "Reader for ESATAN TMD thermal model files.")
      .def(nb::init<ThermalMathematicalModel &>(), "model"_a,
           nb::keep_alive<1, 2>(),
           "Create a reader bound to a ThermalMathematicalModel.")
      .def(
          "read_tmd",
          [](ESATANReader &self, const std::string &filepath) {
            utils::read_tmd_file(filepath, [&] { self.read_tmd(filepath); });
          },
          "filepath"_a, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
          "Read an ESATAN TMD file into the associated model. Raises RuntimeError for a "
          "file that cannot be read.")
      .def_rw("verbose", &ESATANReader::verbose,
              "Enable verbose logging during file reading.");

  nb::class_<ThermalMathematicalModel> cls(
      m, "ThermalMathematicalModel",
      "Top-level thermal mathematical model.\n\n"
      "Aggregates a thermal network (nodes and couplings),\n"
      "parameters, formulas, thermal data tables, and\n"
      "solver callbacks. Non-copyable.",
      nb::type_slots(tmm_gc_slots));
  cls.def(nb::init<std::string>(), "model_name"_a,
           nb::call_policy<utils::RecordSelf<record_tmm>>(),
           "Create a model with an empty network.")
      .def(nb::init<std::string, std::shared_ptr<ThermalNetwork>,
                    std::shared_ptr<Parameters>, std::shared_ptr<Formulas>,
                    std::shared_ptr<ThermalData>>(),
           "model_name"_a, "network"_a, "parameters"_a, "formulas"_a,
           "thermal_data"_a, "Create a model from all existing components.")
      .def_prop_rw(
          "name",
          [](ThermalMathematicalModel &self) -> std::string & {
            return self.name;
          },
          [](ThermalMathematicalModel &self, const std::string &v) {
            self.name = v;
          },
          nb::rv_policy::reference_internal, "Model name.")
      .def_prop_rw(
          "time",
          [](ThermalMathematicalModel &self) -> double & { return self.time; },
          [](ThermalMathematicalModel &self, double value) {
            self.time = value;
          },
          nb::rv_policy::reference_internal, "Current simulation time [s].")
      .def_prop_ro(
          "network",
          [](ThermalMathematicalModel &self) -> ThermalNetwork & {
            return self.network();
          },
          nb::rv_policy::reference_internal, "Reference to the ThermalNetwork.")
      .def_prop_ro(
          "network_ptr",
          [](ThermalMathematicalModel &self) { return self.network_ptr(); },
          "Shared pointer to the ThermalNetwork.")
      .def_prop_ro(
          "nodes",
          [](ThermalMathematicalModel &self) -> Nodes & {
            return self.nodes();
          },
          nb::rv_policy::reference_internal,
          "Reference to the Nodes container.")
      .def_prop_ro(
          "nodes_ptr",
          [](ThermalMathematicalModel &self) { return self.nodes_ptr(); },
          "Shared pointer to the Nodes container.")
      .def_prop_ro(
          "conductive_couplings",
          [](ThermalMathematicalModel &self) -> ConductiveCouplings & {
            return self.conductive_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the ConductiveCouplings.")
      .def_prop_ro(
          "radiative_couplings",
          [](ThermalMathematicalModel &self) -> RadiativeCouplings & {
            return self.radiative_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the RadiativeCouplings.")
      .def_prop_ro(
          "parameters",
          [](ThermalMathematicalModel &self) -> Parameters & {
            return self.parameters();
          },
          nb::rv_policy::reference_internal,
          "Reference to the Parameters store.")
      .def_prop_ro(
          "formulas",
          [](ThermalMathematicalModel &self) -> Formulas & {
            return self.formulas();
          },
          nb::rv_policy::reference, nb::call_policy<utils::KeepOwner<Formulas>>(),
          "Reference to the Formulas collection.")
      .def_prop_ro(
          "thermal_data",
          [](ThermalMathematicalModel &self) -> ThermalData & {
            return self.thermal_data();
          },
          nb::rv_policy::reference_internal,
          "Reference to the ThermalData store.")
      .def_prop_ro(
          "solvers",
          [](ThermalMathematicalModel &self) -> SolverRegistry & {
            return self.solvers();
          },
          nb::rv_policy::reference_internal,
          "Reference to the associated SolverRegistry.")
      .def("status", &ThermalMathematicalModel::status,
           "The counters of the model as it is now (see ModelStatus): its nodes, "
           "couplings, formulas and parameters. To know whether a solver must be "
           "initialised again, ask the solver: Solver.is_initialized().")
      .def("structure_versions", &ThermalMathematicalModel::structure_versions,
           "Structure versions of the nodes and of the conductive and radiative "
           "couplings (see StructureVersions). Solvers compare them with the "
           "snapshot taken by initialize().")
      .def_prop_ro(
          "entities",
          [](ThermalMathematicalModel &self) -> EntitiesHelper & {
            return self.entities();
          },
          nb::rv_policy::reference_internal,
          "Structured helper for thermal entity lookup.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, const Node &node) {
            self.add_node(node);
          },
          "node"_a, "Add a Node object to the model.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, const Node &node, SubmodelId submodel) {
            self.add_node(node, submodel);
          },
          "node"_a, nb::kw_only(), "submodel"_a, "Add a Node object to a submodel.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, Index node_num) {
            self.add_node(node_num);
          },
          "node_num"_a, "Add a default node by user node number.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, NodeNum node_num, SubmodelId submodel) {
            self.add_node(node_num, submodel);
          },
          "node_num"_a, nb::kw_only(), "submodel"_a, "Add a default node to a submodel.")
      .def(
          "add_conductive_coupling",
          [](ThermalMathematicalModel &self, Index node_1, Index node_2,
             double value) {
            self.add_conductive_coupling(node_1, node_2, value);
          },
          "node_1"_a, "node_2"_a, "value"_a,
          "Add a conductive coupling [W/K] between two nodes.")
      .def(
          "add_conductive_coupling",
          [](ThermalMathematicalModel &self, const Coupling &coupling) {
            self.add_conductive_coupling(coupling);
          },
          "coupling"_a, "Add a conductive coupling from a Coupling object.")
      .def(
          "add_conductive_coupling",
          [](ThermalMathematicalModel &self, NodeNum node_1, NodeNum node_2, double value,
             SubmodelId submodel_1, SubmodelId submodel_2) {
            self.add_conductive_coupling(node_1, node_2, value, submodel_1, submodel_2);
          },
          "node_1"_a, "node_2"_a, "value"_a, nb::kw_only(), "submodel_1"_a,
          "submodel_2"_a, coupling_sm_doc)
      .def(
          "add_radiative_coupling",
          [](ThermalMathematicalModel &self, Index node_1, Index node_2,
             double value) {
            self.add_radiative_coupling(node_1, node_2, value);
          },
          "node_1"_a, "node_2"_a, "value"_a,
          "Add a radiative coupling [m^2] between two nodes.")
      .def(
          "add_radiative_coupling",
          [](ThermalMathematicalModel &self, const Coupling &coupling) {
            self.add_radiative_coupling(coupling);
          },
          "coupling"_a, "Add a radiative coupling from a Coupling object.")
      .def(
          "add_radiative_coupling",
          [](ThermalMathematicalModel &self, NodeNum node_1, NodeNum node_2, double value,
             SubmodelId submodel_1, SubmodelId submodel_2) {
            self.add_radiative_coupling(node_1, node_2, value, submodel_1, submodel_2);
          },
          "node_1"_a, "node_2"_a, "value"_a, nb::kw_only(), "submodel_1"_a,
          "submodel_2"_a, coupling_sm_doc)
      .def("find_entity", &ThermalMathematicalModel::find_entity, "text"_a,
           nb::keep_alive<0, 1>(),
           "Resolve an entity string (\"T5\", \"GL(1,2)\", \"T:panel:5\", "
           "\"GL(panel:5,12)\") to an Entity, or None if invalid.")
      .def("entity", &ThermalMathematicalModel::entity, "text"_a,
           nb::keep_alive<0, 1>(),
           "Resolve an entity string to an Entity, raising if invalid.")
      // ── Callbacks ───────────────────────────────────────────────────
      .def("callback_solver_loop",
           &ThermalMathematicalModel::callback_solver_loop,
           "Execute all registered solver-loop callbacks.")
      .def("callback_transient_time_change",
           &ThermalMathematicalModel::callback_transient_time_change,
           "Execute all registered time-change callbacks.")
      .def("callback_transient_after_timestep",
           &ThermalMathematicalModel::callback_transient_after_timestep,
           "Execute all registered after-timestep callbacks.")
      .def(
          "read_tmd",
          [](ThermalMathematicalModel &self, const std::string &filepath,
             bool verbose) {
            ESATANReader reader(self);
            reader.verbose = verbose;
            utils::read_tmd_file(filepath, [&] { reader.read_tmd(filepath); });
          },
          "filepath"_a, "verbose"_a = false,
          "Read an ESATAN TMD file into this model. Raises RuntimeError for a file that "
          "cannot be read.")
      .def_rw("callbacks_active", &ThermalMathematicalModel::callbacks_active,
              "Turns the user callbacks (C and Python) on or off. The model time "
              "and the formulas are updated in every callback regardless; the "
              "formulas have their own switch, Formulas.active.")
      .def_rw("c_callbacks_active",
              &ThermalMathematicalModel::c_callbacks_active,
              "Enable/disable C function-pointer callbacks.")
      .def_rw("python_callbacks_active",
              &ThermalMathematicalModel::python_callbacks_active,
              "Enable/disable Python callbacks.")
      .def_rw("python_extern_callback_solver_loop",
              &ThermalMathematicalModel::python_extern_callback_solver_loop,
              "Python callable invoked each solver iteration.")
      .def_rw("python_extern_callback_transient_time_change",
              &ThermalMathematicalModel::
                  python_extern_callback_transient_time_change,
              "Python callable invoked when simulation time changes.")
      .def_rw("python_extern_callback_transient_after_timestep",
              &ThermalMathematicalModel::
                  python_extern_callback_transient_after_timestep,
              "Python callable invoked after each transient timestep.");

  bind_submodel_registry(cls);
  bind_flatten_and_copy<record_tmm_copy>(cls);
  cls.def("copy", &ThermalMathematicalModel::copy, "new_name"_a = nb::none(),
          "with_thermal_data"_a = false,
          nb::call_policy<utils::RecordCopy<record_tmm_copy>>(),
          "An independent copy of the model: changing either never changes the "
          "other.\n\n"
          "It is named `new_name`, or the name + \"_copy\", and has the nodes, "
          "couplings, submodels, parameters, tables, expression formulas and "
          "time of this model, and its thermal data only with "
          "with_thermal_data. Callable formulas are left out, with a warning: "
          "a function cannot be copied. Solvers and callbacks are not copied. "
          "It is the only way to copy a model.");
  bind_flows(cls);
  bind_add_nodes(cls);
  constexpr auto conductive = static_cast<ConductiveCouplings &(ThermalMathematicalModel::*)() noexcept>(
      &ThermalMathematicalModel::conductive_couplings);
  constexpr auto radiative = static_cast<RadiativeCouplings &(ThermalMathematicalModel::*)() noexcept>(
      &ThermalMathematicalModel::radiative_couplings);
  bind_model_couplings_of<conductive, NodeNum>(cls, "add_conductive_couplings");
  bind_model_couplings_of<conductive, std::int32_t>(cls, "add_conductive_couplings");
  bind_model_couplings_of<radiative, NodeNum>(cls, "add_radiative_couplings");
  bind_model_couplings_of<radiative, std::int32_t>(cls, "add_radiative_couplings");

  register_thermal_model(m);
}

} // namespace pycanha::bindings::tmm
