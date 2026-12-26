:mod:`pycanha_core.gmm` — Geometry and mesh classes
===================================================

.. currentmodule:: pycanha_core.gmm

The primitives of the Geometrical Mathematical Model (GMM), their thermal mesh,
the coordinate transformations and the hierarchy that holds them.

Primitives
----------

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

.. autofunction:: active_side_includes

.. autoclass:: ThermalMesh
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: MeshOptions
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: UvMesher
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TriMeshD
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: TriMeshF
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

Materials
---------

.. autoclass:: BulkMaterial
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: OpticalMaterial
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: Color
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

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

.. autofunction:: is_closed_solid

.. autoclass:: GeometryModel
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Functions on primitives and meshes
----------------------------------

.. autofunction:: transform

.. autofunction:: distance

.. autofunction:: compute_areas

.. autofunction:: compute_face_areas

.. autofunction:: compute_centroids

.. autofunction:: compute_face_normals

.. autofunction:: bounding_box

.. autofunction:: is_watertight

.. autofunction:: has_consistent_face_ids
