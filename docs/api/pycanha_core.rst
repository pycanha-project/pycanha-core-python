:mod:`pycanha_core` — Top-level package
=======================================

.. currentmodule:: pycanha_core

The compiled bindings of the ``pycanha-core`` C++ library. The top-level
package holds the package metadata utilities and the submodules. Logging
control lives in :doc:`pycanha_core.log`.

Utilities
---------

.. autofunction:: print_package_info

.. autodata:: __version__

   The installed ``pycanha-core`` distribution version, e.g. ``"0.24.0"``.

.. autodata:: MKL_ENABLED

   Whether the extension is built with Intel MKL (the PARDISO and LAPACK
   solver backends).

.. autodata:: ACCELERATE_ENABLED

   Whether the extension is built with Apple Accelerate (the ACCELERATE solver
   backend, which also needs macOS 15.5 or newer: see
   :func:`pycanha_core.solvers.accelerate_available`).

Threads
-------

Two process-wide thread counts: the solver threads (the solvers and the
formulas) and the application threads (the boolean cuts of the geometry, the
conduction network and the assembly of the radiative matrices).

.. autofunction:: solver_threads
.. autofunction:: application_threads
.. autofunction:: set_threads
.. autofunction:: set_solver_threads
.. autofunction:: set_application_threads
.. autofunction:: physical_cores

Convenience exports
-------------------

:class:`~pycanha_core.tmm.NodeType` and :class:`~pycanha_core.log.LogLevel` are
re-exported at package level. They are documented on the
:doc:`pycanha_core.tmm` and :doc:`pycanha_core.log` pages.

.. autodata:: NodeType

.. autodata:: LogLevel
