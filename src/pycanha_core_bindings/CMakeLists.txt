
cmake_minimum_required(VERSION 3.25)

project(pycanha_core_bindings LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Emit compile_commands.json so editors / clangd can resolve nanobind, Eigen and
# pycanha-core headers (the bindings *.hpp otherwise flood with unresolved-include
# errors in the IDE even though the build is clean).
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python COMPONENTS Interpreter Development REQUIRED)

# On Linux nanobind compiles its library with -mtls-dialect=gnu2 when the
# compiler accepts it. Its trampolines hold a thread-local variable, so the
# linker then makes the extension require GLIBC_ABI_GNU2_TLS, which auditwheel
# rejects for every manylinux tag that Ubuntu 24.04 or Debian 13 can install.
# Setting the result of nanobind's compiler check beforehand keeps the default
# dialect; it costs about 0.25 ns per call into a Python override.
set(NB_HAS_MTLS_GNU2 OFF CACHE INTERNAL "")
find_package(nanobind CONFIG REQUIRED)
find_package(pycanha-core CONFIG REQUIRED)

nanobind_add_module(pycanha_core MODULE
    pycanha-core-wrapper.cpp
)

target_link_libraries(pycanha_core PRIVATE pycanha-core::pycanha-core)

# pycanha_core.__version__: the distribution version from pyproject.toml, as
# scikit-build-core passes it (the full string, pre-release and local parts
# included), so the attribute always equals the installed version.
if(NOT DEFINED SKBUILD_PROJECT_VERSION_FULL)
    message(FATAL_ERROR
        "SKBUILD_PROJECT_VERSION_FULL is not set. Build through "
        "scikit-build-core (pip install / python -m build), which passes the "
        "version from pyproject.toml.")
endif()
target_compile_definitions(pycanha_core PRIVATE
    PYCANHA_CORE_PYTHON_VERSION="${SKBUILD_PROJECT_VERSION_FULL}"
)

# So that one binding header can include another by its "bindings/<area>/..."
# path. Without it only the wrapper, which sits in this directory, can use that
# spelling: GCC resolves a quoted include against the including file's own
# directory, not against the translation unit's.
target_include_directories(pycanha_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(pycanha_core PROPERTIES
    BUILD_RPATH "\$ORIGIN/../../.."
    INSTALL_RPATH "\$ORIGIN/../../.."
)

install(TARGETS pycanha_core DESTINATION pycanha_core)

# Install runtime Python files (__init__.py, py.typed)
install(
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../pycanha_core/
    DESTINATION pycanha_core
    FILES_MATCHING
    PATTERN "*.py"
    PATTERN "py.typed"
)

# Type stubs: either generate from compiled module or use pregenerated ones
set(PYCANHA_PREGENERATED_STUBS_DIR "" CACHE PATH
    "Path to pregenerated .pyi stubs. If set, skip nanobind stub generation.")

if(PYCANHA_PREGENERATED_STUBS_DIR)
    message(STATUS "Using pregenerated stubs from: ${PYCANHA_PREGENERATED_STUBS_DIR}")
    install(
        DIRECTORY "${PYCANHA_PREGENERATED_STUBS_DIR}/"
        DESTINATION pycanha_core
        FILES_MATCHING
        PATTERN "*.pyi"
        PATTERN "py.typed"
    )
else()
    message(STATUS "Generating stubs with nanobind")
    set(STUB_DIR "${CMAKE_CURRENT_BINARY_DIR}/stubs")

    nanobind_add_stub(
        pycanha_core_init_stub
        MODULE pycanha_core
        OUTPUT "${STUB_DIR}/__init__.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
        MARKER_FILE "${STUB_DIR}/py.typed"
        PATTERN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/stubgen_patterns.txt"
    )

    nanobind_add_stub(
        pycanha_core_gmm_stub
        MODULE pycanha_core.gmm
        OUTPUT "${STUB_DIR}/gmm.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    nanobind_add_stub(
        pycanha_core_tmm_stub
        MODULE pycanha_core.tmm
        OUTPUT "${STUB_DIR}/tmm.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    nanobind_add_stub(
        pycanha_core_parameters_stub
        MODULE pycanha_core.parameters
        OUTPUT "${STUB_DIR}/parameters.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    # solvers has submodules, so its stubs are a package directory:
    # solvers/__init__.pyi plus one file per submodule.
    nanobind_add_stub(
        pycanha_core_solvers_stub
        MODULE pycanha_core.solvers
        OUTPUT "${STUB_DIR}/solvers/__init__.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    foreach(SOLVERS_SUBMODULE IN ITEMS steady transient sensitivity)
        nanobind_add_stub(
            pycanha_core_solvers_${SOLVERS_SUBMODULE}_stub
            MODULE pycanha_core.solvers.${SOLVERS_SUBMODULE}
            OUTPUT "${STUB_DIR}/solvers/${SOLVERS_SUBMODULE}.pyi"
            PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
            DEPENDS pycanha_core
        )
    endforeach()

    nanobind_add_stub(
        pycanha_core_radiative_stub
        MODULE pycanha_core.radiative
        OUTPUT "${STUB_DIR}/radiative.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    nanobind_add_stub(
        pycanha_core_conduction_stub
        MODULE pycanha_core.conduction
        OUTPUT "${STUB_DIR}/conduction.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    nanobind_add_stub(
        pycanha_core_log_stub
        MODULE pycanha_core.log
        OUTPUT "${STUB_DIR}/log.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:pycanha_core>"
        DEPENDS pycanha_core
    )

    install(
        DIRECTORY "${STUB_DIR}/"
        DESTINATION pycanha_core
        FILES_MATCHING
        PATTERN "*.pyi"
        PATTERN "py.typed"
    )
endif()

