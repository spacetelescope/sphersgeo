.. image:: https://github.com/spacetelescope/branding/blob/81b7021231e885bda9c022e6c082b3cf26009b3b/stsci_pri_combo_mark_horizonal_light_bkgd.svg?raw=true
   :width: 83%
   :target: https://stsci.edu
   :class: only-light
.. image:: https://github.com/spacetelescope/branding/blob/81b7021231e885bda9c022e6c082b3cf26009b3b/stsci_pri_combo_mark_horizonal_dark_bkgd.svg?raw=true
   :width: 83%
   :target: https://stsci.edu
   :class: only-dark

=========
sphersgeo
=========

`sphersgeo <https://github.com/spacetelescope/sphersgeo>`_
is an object-oriented spherical geometry package written in Rust with Python accessor classes and methods.

.. tab:: Python

   .. code-block:: shell

      pip install sphersgeo

.. tab:: Rust

   .. code-block:: shell

      cargo install --git https://github.com/spacetelescope/sphersgeo

.. attention::
   `sphersgeo` is still in development
   and does not currently implement all the robust functionality provided by
   planar geometry packages such as `geo <https://docs.rs/geo/>`_ or `Shapely <https://shapely.readthedocs.io/>`_.

.. toctree::
   :maxdepth: 2

   geometry.rst

.. toctree::
   :maxdepth: 2
   :caption: Python API

   python/sphericalpoint.rst
   python/arcstring.rst
   python/sphericalpolygon.rst

.. toctree::
   :maxdepth: 1
   :caption: Other

   changes.rst

Contributing
------------

``sphersgeo`` is an open source package written in Python.
The source code is `available on GitHub <https://github.com/spacetelescope/sphersgeo>`_.
New contributions and contributors are very welcome!

We strive to provide a welcoming community by abiding with our `CODE_OF_CONDUCT.md <https://github.com/spacetelescope/sphersgeo/blob/main/CODE_OF_CONDUCT.md>`_.
