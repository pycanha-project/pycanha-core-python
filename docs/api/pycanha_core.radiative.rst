:mod:`pycanha_core.radiative` — GPU raytraced radiative engine
==============================================================

.. currentmodule:: pycanha_core.radiative

Device discovery, scene setup, and the view factor, exchange and solar
accumulators, together with the CPU-side Gebhart and aggregation services. The
binding is a one to one exposure of the C++ engine.

.. autodata:: num_virtual_columns
.. autodata:: space_column_offset
.. autodata:: inactive_column_offset
.. autodata:: lost_column_offset

Device discovery
----------------

.. autofunction:: is_available
.. autofunction:: enumerate_devices

.. autoclass:: DeviceInfo
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Device
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Scene inputs
------------

.. autoclass:: PartKind
   :members:

.. autoclass:: Band
   :members:

.. autoclass:: ScenePart
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: MaterialTable
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SolarState
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Settings
--------

.. autoclass:: TraceSettings
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: AccumLayout
   :members:

.. autoclass:: TriangulationMode
   :members:

.. autoclass:: TriangulationConfig
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: AccumConfig
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Scene and accumulators
----------------------

.. autoclass:: RadiativeScene
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: VfAccumulator
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExchangeAccumulator
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SolarAccumulator
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Results
-------

Sparse results are returned as ``scipy.sparse.csr_matrix``, and sparse
arguments accept the same type. A matrix result holds the upper triangle of the
symmetric extensive quantity. The virtual bucket columns follow the real face
columns.

.. autoclass:: TraceStats
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: VfResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExchangeResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SolarResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Couplings that follow the temperature
-------------------------------------

With a temperature-dependent emissivity, the radiative couplings depend on the
solution. A :class:`RadiativeRetracer` traces them again during the solve.

.. code-block:: python

   options = pcc.radiative.RetracerOptions(retrace_dT=5.0)  # [K]
   retracer = pcc.radiative.RadiativeRetracer(device, tm.gmm, tm.tmm, space_node, options)
   retracer.initialize()
   solver.set_retracer(retracer)
   solver.initialize()
   solver.solve()

.. autoclass:: RadiativeRetracer
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: RetracerOptions
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: RetracerStatistics
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: PatternState
   :members:
   :undoc-members:

Memory sizing
-------------

.. autoclass:: MemoryEstimate
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: estimate_memory

Gebhart services (CPU)
----------------------

.. autofunction:: gebhart_factors
.. autofunction:: gebhart_node_factors

Aggregation services (CPU)
--------------------------

.. autoclass:: AggregateResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: aggregate_nodes
.. autofunction:: aggregate_matrix
.. autofunction:: aggregate_flux
