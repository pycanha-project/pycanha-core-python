:mod:`pycanha_core.parameters` — Parameters and formulas
========================================================

.. currentmodule:: pycanha_core.parameters

Named parameters and tables, the entities a formula can write or read, and the
formulas themselves.

Parameters and tables
---------------------

A formula reads a parameter by its name and calls a table by its name:
``"2 * k(T1)"`` is twice the value of the table ``k`` at the temperature of
node 1.

.. autoclass:: Parameters
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Table
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TableRange
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TableGeneration
   :members:
   :undoc-members:

Entities
--------

An entity is one value of the thermal network: ``T1`` is the temperature of
node 1, and ``GL(1,2)`` the conductive coupling between nodes 1 and 2. A node
of a submodel is written ``name:number``: ``T:panel:7``, ``GL(1,panel:7)``.

.. autoclass:: EntityType
   :members:
   :undoc-members:

.. autoclass:: Entity
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Formulas
--------

A formula writes one entity: an expression of parameters, tables and other
entities, or a Python function. ``Formulas.add_formula`` takes the target and the
expression, ``Formulas.add_callable_formula`` the target and the function.
``initialize()`` of a solver compiles the formulas, and ``solve()`` applies them
before every linear solve.

.. autoclass:: Formulas
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FormulaKind
   :members:
   :undoc-members:

.. autoclass:: Formula
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExpressionFormula
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: CallableFormula
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FormulaDependencies
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FormulaIterator
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DerivativeParameterRegistry
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Formula templates
-----------------

A template writes a formula once for many entities. ``{a}`` inside an entity
stands for a node number, and ``{g}`` on its own for a number. Each slot takes
an array with one value per formula.

.. code-block:: python

   import numpy as np
   import pycanha_core as pcc

   par = pcc.parameters
   tmm = pcc.tmm.ThermalMathematicalModel("bar")
   nodes = np.arange(1, 1001)
   tmm.add_nodes(nodes, T=np.full(1000, 300.0))
   tmm.add_conductive_couplings(nodes[:-1], nodes[1:], np.ones(999))
   # Conductivity [W/(m K)] against temperature [K].
   conductivity = pcc.tmm.LookupTable1D(np.array([200.0, 400.0]), np.array([150.0, 170.0]))
   tmm.parameters.add_table("k", conductivity)

   # Conductance = (area / length) * k(mean temperature), for 999 couplings.
   tmm.formulas.add_formulas(
       par.FormulaTemplate("GL({a},{b})", "{g} * k((T{a} + T{b}) / 2)"),
       nodes=[par.NodeSlot("a", nodes[:-1]), par.NodeSlot("b", nodes[1:])],
       numbers=[par.NumberSlot("g", np.full(999, 1e-3))],
   )

``Formulas.add_generated_formulas`` does the same for a program that makes
formulas and may run again: it takes the origin of the formulas and keeps those
that rank higher.

.. autoclass:: FormulaTemplate
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: NodeSlot
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: NumberSlot
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: GeneratedFormula
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: GenerationReport
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FailedFormula
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Who made a value
----------------

Every node, node value, coupling, table and formula records who made it. A
write that names its source takes effect only on what does not rank higher: the
user over a file, and a file over a generator.

.. autoclass:: Origin
   :members:
   :undoc-members:

.. autoclass:: OriginRank
   :members:
   :undoc-members:

.. autofunction:: rank

.. autofunction:: may_overwrite
