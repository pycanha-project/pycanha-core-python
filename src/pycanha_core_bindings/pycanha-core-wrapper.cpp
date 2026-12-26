#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <vector>

#include "bindings/conduction/conduction.hpp"
#include "bindings/gmm/geometry.hpp"
#include "bindings/gmm/face_pair_geometry.hpp"
#include "bindings/gmm/geometrymodel.hpp"
#include "bindings/gmm/materials.hpp"
#include "bindings/gmm/mesh.hpp"
#include "bindings/gmm/ops.hpp"
#include "bindings/gmm/primitives.hpp"
#include "bindings/gmm/thermalmesh.hpp"
#include "bindings/gmm/transformations.hpp"
#include "bindings/gmm/trimesh.hpp"
#include "bindings/parameters/parameters.hpp"
#include "bindings/radiative/radiative.hpp"
#include "bindings/solvers/solvers.hpp"
#include "bindings/thermaldata/thermaldata.hpp"
#include "bindings/tmm/couplings.hpp"
#include "bindings/tmm/existing.hpp"
#include "bindings/tmm/nodes.hpp"
#include "bindings/tmm/thermalmathematicalmodel.hpp"
#include "bindings/tmm/thermalnetwork.hpp"
#include "bindings/utils/logger.hpp"
#include "bindings/utils/threads.hpp"
#include "pycanha-core/config.hpp"
#include "pycanha-core/utils/package_info.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // for _a shorthand

using namespace pycanha;

using namespace gmm;
using namespace pycanha::bindings::parameters;
using namespace pycanha::bindings::solvers;
using namespace pycanha::bindings::thermaldata;
using namespace pycanha::bindings::tmm;
using namespace pycanha::bindings::utils;

NB_MODULE(pycanha_core, m) {
  // First: it reads the environment preset that decides how loud the rest of
  // the import is, and every other module can log while it registers.
  nb::module_ log_submodule =
      m.def_submodule("log", "What pycanha records and what it displays");
  register_logging(log_submodule);

  nb::module_ parameters_submodule =
      m.def_submodule("parameters", "Thermal parameters and formulas");
  register_origin(parameters_submodule);

  nb::module_ gmm_submodule =
      m.def_submodule("gmm", "Geometrical Mathematical Model");

  // Primitives: nine independent value classes (no base). The Primitive
  // variant maps each to its concrete Python type via <nanobind/stl/variant.h>.
  Triangle_b(gmm_submodule);
  Rectangle_b(gmm_submodule);
  Quadrilateral_b(gmm_submodule);
  Disc_b(gmm_submodule);
  Cylinder_b(gmm_submodule);
  Cone_b(gmm_submodule);
  Sphere_b(gmm_submodule);
  Paraboloid_b(gmm_submodule);
  Cube_b(gmm_submodule);
  TriangularPrism_b(gmm_submodule);

  // Materials (shared_ptr-held inside ThermalMesh).
  Color_b(gmm_submodule);
  BulkMaterial_b(gmm_submodule);
  OpticalMaterial_b(gmm_submodule);

  // Meshes and transforms. The active-side enum must exist before the
  // ThermalMesh properties that expose it.
  ActiveSide_b(gmm_submodule);
  ThermalMesh_b(gmm_submodule);
  pycanha::bindings::gmm::FacePairGeometry_b(gmm_submodule);
  CoordinateTransformation_b(gmm_submodule);
  TriMeshD_b(gmm_submodule);
  TriMeshF_b(gmm_submodule);

  // Meshing driver and free operations.
  MeshOptions_b(gmm_submodule);
  UvMesher_b(gmm_submodule);
  mesh_ops_b(gmm_submodule);
  ops_b(gmm_submodule);

  // Scene tree (base first, then concrete types). CutSense is the type of
  // default arguments of the cut group.
  CutSense_b(gmm_submodule);
  Geometry_b(gmm_submodule);
  GeometryItem_b(gmm_submodule);
  GeometryGroup_b(gmm_submodule);
  GeometryGroupCutted_b(gmm_submodule);
  is_closed_solid_b(gmm_submodule);

  // Model.
  GeometryModel_b(gmm_submodule);

  nb::module_ tmm_submodule =
      m.def_submodule("tmm", "Thermal Mathematical Model");
  register_existing_data(tmm_submodule);
  register_nodes(tmm_submodule);
  register_couplings(tmm_submodule);
  register_thermalnetwork(tmm_submodule);

  // Register thermaldata types (enums, series, lookup tables)
  // before ThermalData which uses them.
  register_thermaldata_types(tmm_submodule);
  register_thermal_data(tmm_submodule);

  register_tables(parameters_submodule);
  register_parameters(parameters_submodule);
  register_entities(parameters_submodule);
  register_formulas(parameters_submodule);

  // Before ThermalModel: its build_tmm_from_gmm has a TmmBuildOptions default
  // argument, and nanobind converts a default value to Python when the method
  // is defined, not when it is called.
  nb::module_ conduction_submodule =
      m.def_submodule("conduction", "gmm -> tmm conduction builder");
  pycanha::bindings::conduction::register_conduction(conduction_submodule);

  register_thermal_mathematical_model(tmm_submodule);

  nb::module_ solvers_submodule = m.def_submodule("solvers", "Thermal solvers");
  register_solvers(solvers_submodule);

  nb::module_ radiative_submodule =
      m.def_submodule("radiative", "GPU-raytraced radiative engine");
  pycanha::bindings::radiative::register_radiative(radiative_submodule);

  // Re-export commonly used enums at the package root for convenience.
  if (nb::hasattr(log_submodule, "LogLevel")) {
    m.attr("LogLevel") = log_submodule.attr("LogLevel");
  }
  if (nb::hasattr(tmm_submodule, "NodeType")) {
    m.attr("NodeType") = tmm_submodule.attr("NodeType");
  }
  if (nb::hasattr(parameters_submodule, "EntityType")) {
    m.attr("EntityType") = parameters_submodule.attr("EntityType");
  }
  if (nb::hasattr(tmm_submodule, "InterpolationMethod")) {
    m.attr("InterpolationMethod") = tmm_submodule.attr("InterpolationMethod");
  }
  if (nb::hasattr(tmm_submodule, "ExtrapolationMethod")) {
    m.attr("ExtrapolationMethod") = tmm_submodule.attr("ExtrapolationMethod");
  }
  if (nb::hasattr(tmm_submodule, "DataModelAttribute")) {
    m.attr("DataModelAttribute") = tmm_submodule.attr("DataModelAttribute");
  }

  register_threads(m);

  m.def("print_package_info", &print_package_info,
        "Print build and dependency information.");

  // From the configuration header of the pycanha-core package this module is
  // built against, so they describe the library it is linked with.
  m.attr("MKL_ENABLED") = pycanha::MKL_ENABLED;
  m.attr("ACCELERATE_ENABLED") = pycanha::ACCELERATE_ENABLED;
  // The pycanha-core distribution version, passed in from pyproject.toml.
  m.attr("__version__") = PYCANHA_CORE_PYTHON_VERSION;
}
