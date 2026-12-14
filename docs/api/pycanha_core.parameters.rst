:mod:`pycanha_core.parameters` — Parameters and formulas
========================================================

.. currentmodule:: pycanha_core.parameters

Parameter storage, the tables formulas call, the entities a formula can be
bound to, and the formula types themselves.

Parameters
----------

.. autoclass:: Parameters
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Table
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TableGeneration
   :members:
   :undoc-members:

.. autoclass:: TableRange
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Origins
-------

.. autoclass:: Origin
   :members:
   :undoc-members:

Entities
--------

.. autoclass:: EntityType
   :members:
   :undoc-members:

.. autoclass:: Entity
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Formulas
--------

.. autoclass:: FormulaKind
   :members:
   :undoc-members:

.. autoclass:: Formula
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: ExpressionFormula
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: CallableFormula
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Formulas
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FormulaDependencies
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Generated formulas
------------------

.. autoclass:: FormulaTemplate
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
