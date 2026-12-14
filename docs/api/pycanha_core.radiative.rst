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

Escape-direction tally
----------------------

An exchange accumulator built with an :class:`EscapeTallyConfig` also bins the
energy that leaves the scene by the direction it leaves in, on a
:class:`DirectionGrid` of equal solid-angle cells
(:attr:`ExchangeResult.escape`).

.. autoclass:: EscapeTallyConfig
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DirectionGrid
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

.. autoclass:: NodeExchangeAccumulator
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

.. autoclass:: NodeExchangeResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SolarResult
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Memory sizing
-------------

.. autoclass:: MemoryEstimate
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: estimate_memory
.. autofunction:: estimate_node_memory

Temperature-dependent emissivity
--------------------------------

A :class:`RadiativeRetracer` attached to a solver
(:meth:`pycanha_core.solvers.Solver.set_retracer`) traces the IR couplings
again as the temperatures move, with the emissivity of each face read from the
table its material names
(:attr:`pycanha_core.gmm.OpticalMaterial.emissivity_ir_table`).

.. autoclass:: RadiativeRetracer
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: PatternState
   :members:
   :undoc-members:

.. autoclass:: RetracerStatistics
   :members:
   :exclude-members: __dict__, __weakref__, __module__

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

Distant sphere fold (CPU)
-------------------------

The loads a distant sphere (a planet) sends at many positions, from direction
maps of the spacecraft: the covered share of every cell of the maps' grid, and
the sphere's lit share seen through it, at every position.

.. autoclass:: DirectionSamples
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SphereFold
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: fold_distant_sphere
