:mod:`pycanha_core.tmm` — Thermal model classes
===============================================

.. currentmodule:: pycanha_core.tmm

Nodes, couplings, time-dependent data and the Thermal Mathematical Model (TMM)
that holds them.

Enumerations
------------

.. autoclass:: NodeType
   :members:
   :undoc-members:

.. autoclass:: InterpolationMethod
   :members:
   :undoc-members:

.. autoclass:: ExtrapolationMethod
   :members:
   :undoc-members:

.. autoclass:: NodeAttribute
   :members:
   :undoc-members:

.. autoclass:: CouplingMerge
   :members:
   :undoc-members:

Node numbers
------------

A node number is a 64-bit integer between ``MIN_NODE_NUM`` and
``MAX_NODE_NUM``.

.. autodata:: MIN_NODE_NUM

   The smallest node number, ``-(2**47 - 1)``.

.. autodata:: MAX_NODE_NUM

   The largest node number, ``2**47 - 1``.

.. autodata:: MAX_NUM_NODES

   The most nodes one model can hold, ``2**31 - 1``.

.. autofunction:: is_valid_node_num

Submodels
---------

Two nodes may have the same number when they belong to different submodels. A
submodel is given by its id, a plain ``int``. Every call on a node takes it as
the keyword ``submodel``, and every call on a coupling as ``submodel_1`` and
``submodel_2``, both of them. Without the keyword a call means ROOT, the
submodel that every model has.

.. code-block:: python

   import numpy as np
   import pycanha_core as pcc

   tmm = pcc.tmm.ThermalMathematicalModel("spacecraft")
   panel = tmm.add_submodel("panel")
   tmm.add_nodes(np.arange(1, 4), T=np.full(3, 300.0))  # nodes 1 to 3 of ROOT
   tmm.add_nodes(np.arange(1, 4), T=np.full(3, 250.0), submodel=panel)
   tmm.conductive_couplings.add_coupling(1, 1, 0.5, submodel_1=0, submodel_2=panel)
   tmm.nodes.get_T(1)  # 300.0
   tmm.nodes.get_T(1, submodel=panel)  # 250.0
   tmm.formulas.add_formula("QI:panel:1", "2 * T:panel:1")

The calls that return node numbers alone raise ``ValueError`` when a node
belongs to a submodel, because the number does not tell which. Use
``node_numbers_sm()`` and ``to_arrays_sm()``, which return the submodels too, or
``flatten()``, which gives every node a number of its own in ROOT.

.. autodata:: ROOT_SUBMODEL

   The id of ROOT, 0.

.. autodata:: MAX_SUBMODEL_ID

   The largest id of a submodel.

.. autoclass:: SubmodelRegistry
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FlattenMapping
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Node keys
~~~~~~~~~

A node key is one integer that holds a number and a submodel. The key of a node
of ROOT is its number.

.. autofunction:: node_key_make

.. autofunction:: node_key_number

.. autofunction:: node_key_submodel

.. autofunction:: node_key_in_submodel

.. autofunction:: node_key_range

.. autodata:: node_key_number_bits

   Bits of a key that hold the number.

.. autodata:: node_key_submodel_base

   The step between the keys of one number in two consecutive submodels.

.. autodata:: node_key_number_bias

   What a key of a submodel adds to the number.

Bulk calls
----------

``add_nodes``, ``add_couplings`` and the bulk ``get_values`` / ``set_values``
take numpy arrays and return a :class:`BulkReport`. Node numbers may be any
integer dtype, and an array of ``int64`` is read without a copy. The calls that
write take ``source``, a :class:`pycanha_core.parameters.Origin`, the user by
default: an entry whose maker ranks higher keeps its value and is counted in
``BulkReport.kept``.

.. autoclass:: BulkReport
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Nodes
-----

.. autoclass:: Node
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Nodes
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Couplings
---------

.. autoclass:: Coupling
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: CouplingSm
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: CouplingMatrices
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Couplings
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ConductiveCouplings
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: RadiativeCouplings
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Who made each value
-------------------

Every node and value of a node, and every coupling, records who made it, as an
:class:`pycanha_core.parameters.Origin`. ``Nodes.owners()``, ``Nodes.source()``
and ``source()`` of the couplings tell it for one, and the classes below for all
of them.

.. autoclass:: NodeOwners
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: NodeSources
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: NodeQuantity
   :members:
   :undoc-members:

.. autofunction:: quantity_of

.. autoclass:: CouplingBlock
   :members:
   :undoc-members:

.. autoclass:: CouplingSources
   :members:
   :exclude-members: __dict__, __weakref__, __module__

What a model already holds
--------------------------

A program that writes a model, such as the conduction builder or the radiative
retracer, takes these options for what the user or a file put there, and reports
what it did.

.. autoclass:: ExistingDataOptions
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExistingValues
   :members:
   :undoc-members:

.. autoclass:: LostItems
   :members:
   :undoc-members:

.. autoclass:: SharedNodes
   :members:
   :undoc-members:

.. autoclass:: ExistingDataReport
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExistingCouplingOptions
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExistingCouplingReport
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Thermal data
------------

.. autoclass:: LookupTable1D
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: LookupTableVec1D
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DenseTimeSeries
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: SparseTimeSeries
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DenseMatrixTimeSeries
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DataTableStore
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: NamedConstants
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Results of a transient
----------------------

.. autoclass:: DataModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DataModelAttribute
   :members:
   :undoc-members:

.. autoclass:: DataModelStore
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Network and model
-----------------

.. autoclass:: StructureVersions
   :members:

.. autoclass:: ModelStatus
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ThermalNetwork
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ThermalData
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ThermalMathematicalModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ThermalModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: EntitiesHelper
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ESATANReader
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Helpers
-------

.. autofunction:: read_tmd_transient
