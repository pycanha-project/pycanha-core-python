:mod:`pycanha_core.conduction` — GMM to TMM conduction builder
==============================================================

.. currentmodule:: pycanha_core.conduction

Turns a ``GeometryModel`` into the nodes and conductive couplings of a
``ThermalMathematicalModel``. The submodule sits between ``gmm`` and ``tmm``,
like ``radiative``, so neither of those two depends on the other.

The usual entry point is
:meth:`pycanha_core.tmm.ThermalModel.build_tmm_from_gmm`, which calls
:func:`build_tmm_from_gmm` below. Each active face that carries a node number
adds its thermal capacity and its centroid to that node. Each pair of adjacent
face pairs gives an in-plane conductive coupling. Face pairs whose two faces
carry different node numbers also give a through-thickness coupling. The
conductively active sides are read from ``conductive_active_side`` of
:class:`pycanha_core.gmm.ThermalMesh`.

Every geometry item builds its own :class:`NetworkPart` from its definition:
capacities are exact for the geometry, and nothing is triangulated unless the
item is cut. The parts are merged and written with the bulk calls. On a cut
item, each face pair's capacity and through-thickness conductance are scaled
by the fraction of its area that survives the cut, and the in-plane couplings
touching a cut face pair are removed and reported, unless
:attr:`TmmBuildOptions.cut_face_pair_links` keeps them over the part of their
shared edge that survives. The node area ``a`` is not
set by the build: it is the triangulated area, filled by
:func:`assign_node_areas`.

Building
--------

.. autofunction:: build_tmm_from_gmm

.. autofunction:: assign_node_areas

.. autoclass:: TmmBuildOptions
   :members:
   :special-members: __init__
   :exclude-members: __dict__, __weakref__, __module__

Temperature-dependent bulk properties
-------------------------------------

A :class:`pycanha_core.gmm.BulkMaterial` may name a conductivity table and a
specific-heat table of the model's parameters. With
:attr:`BulkTables.FORMULAS` (the default) the conductances and capacities it
feeds are written as formulas of the node temperatures, which every solve
applies; :class:`ConductivityMean` chooses where an in-plane conductance reads
the conductivity.

.. autoclass:: BulkTables
   :members:

.. autoclass:: ConductivityMean
   :members:

.. autoclass:: BulkLaw
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: BulkShares
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Network parts
-------------

The two steps of the build, for inspecting or loading one item's contribution
on its own.

.. autofunction:: build_network_part

.. autofunction:: commit_network_parts

.. autoclass:: NetworkPart
   :members:
   :exclude-members: __dict__, __weakref__, __module__

Reports and diagnostics
-----------------------

.. autoclass:: TmmBuildReport
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: BuildDiagnostic
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: DiagnosticCode
   :members:

.. autofunction:: diagnostic_code_name

Link-level services
-------------------

These compute the conductive couplings of a single primitive without building a
model. Use them to check the discretization of one shape in isolation.

.. autoclass:: FacePairLink
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autofunction:: intra_primitive_links

.. autofunction:: for_each_intra_primitive_link

.. autofunction:: through_thickness_conductance

Meridian profile
----------------

Every non-planar primitive is a surface of revolution. The profile carries the
two scalar maps that one-dimensional conduction needs from it: the coordinate
the heat flows along in direction 1, and the potential
``Phi = integral of dl2 / rho`` along the meridian.

.. autofunction:: profile_of

.. autoclass:: MeridianProfile
   :members:
   :exclude-members: __dict__, __weakref__, __module__
