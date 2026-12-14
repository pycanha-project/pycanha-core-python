:mod:`pycanha_core.gmm` — Geometry and mesh classes
===================================================

.. currentmodule:: pycanha_core.gmm

The primitives of the Geometrical Mathematical Model (GMM), their thermal mesh,
the coordinate transformations and the hierarchy that holds them.

Primitives
----------

.. autoclass:: Primitive
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Triangle
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Rectangle
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Quadrilateral
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Cylinder
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Disc
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Cone
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Sphere
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Paraboloid
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

Cutter-only solids
------------------

These bound a volume and are used to subtract from other geometry. They are
never meshed, never radiate and never conduct.

.. autoclass:: Cube
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TriangularPrism
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

Meshes
------

.. autoclass:: ActiveSide
   :members:

.. autoclass:: ThermalMesh
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TriMesh
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TriMeshModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Face-pair geometry
------------------

Exact area and centroid of each face pair of a primitive under its thermal
mesh, from the primitive's definition rather than its triangulation. The
conduction builder takes its thermal capacities from these areas.

.. autoclass:: FacePairGeometryEvaluator
   :members:
   :special-members: __init__, __call__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: FacePairGeometry
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: face_pair_geometry

Transformations
---------------

.. autoclass:: CoordinateTransformation
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Geometry hierarchy
------------------

.. autoclass:: Geometry
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: GeometryItem
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: GeometryGroup
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: GeometryGroupCutted
   :members:
   :special-members: __init__
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: CutSense
   :members:
   :undoc-members:

.. autoclass:: GeometryModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Mesh utility functions
----------------------

.. autofunction:: cdt_trimesher

.. autofunction:: create_2d_rectangular_mesh

.. autofunction:: create_2d_quadrilateral_mesh

.. autofunction:: create_2d_triangular_mesh

.. autofunction:: create_2d_triangular_only_mesh

.. autofunction:: create_2d_disc_mesh