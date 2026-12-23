<a href="https://stsci.edu">
  ![Space Telescope Science Institute](https://github.com/spacetelescope/branding/blob/81b7021231e885bda9c022e6c082b3cf26009b3b/stsci_pri_combo_mark_horizonal_light_bkgd.svg?raw=true#only-light)
  ![Space Telescope Science Institute](https://github.com/spacetelescope/branding/blob/81b7021231e885bda9c022e6c082b3cf26009b3b/stsci_pri_combo_mark_horizonal_dark_bkgd.svg?raw=true#only-dark)
</a>

# sphersgeo

`sphersgeo` is an object-oriented spherical geometry package written in Rust with Python accessor classes and methods.

=== "Python"

    ``` shell
    pip install sphersgeo
    ```

=== "Rust"

    ``` shell
    cargo add --git https://github.com/spacetelescope/sphersgeo
    ```

### Overview

When working on a flat plane (or in otherwise Euclidean operations), geometries are typically categorized into points, linestrings, and polygons.
For instance, the popular Python planar geometry package [`shapely`](https://shapely.readthedocs.io/)
provides [`shapely.Point`][], [`shapely.LineString`][], and [`shapely.Polygon`][],
along with their respective collections [`shapely.MultiPoint`][], [`shapely.MultiLineString`][], and [`shapely.MultiPolygon`][].

`sphersgeo` provides _spherical_ geometries:

* [`sphersgeo.SphericalPoint`][]
* [`sphersgeo.ArcString`][]
* [`sphersgeo.SphericalPolygon`][]

and their collections:

* [`sphersgeo.MultiSphericalPoint`][]
* [`sphersgeo.MultiArcString`][]
* [`sphersgeo.MultiSphericalPolygon`][]

These spherical geometries are analogous to planar points, linestrings, and polygons,
but exist on the surface of a sphere instead of on a plane.

!!! attention

    `sphersgeo` is still in development
    and does not currently implement all the robust functionality provided by
    planar geometry packages such as [`geo`](https://docs.rs/geo/) or [`shapely`](https://shapely.readthedocs.io/).

### Sources and Further Reading

- Toddhunter, I. (1886). Article 99. In Spherical Trigonometry: For the Use of Colleges and Schools (pp. 73–74). [print](https://www.gutenberg.org/files/19770/19770-pdf.pdf).
- Miller, Robert D. Computing the area of a spherical polygon. Graphics Gems IV. p132. 1994. Academic Press. doi:10.5555/180895.180907. [print](https://www.google.com/books/edition/Graphics_Gems_IV/CCqzMm_-WucC?hl=en&gbpv=1&dq=Graphics%20Gems%20IV.%20p132&pg=PA133&printsec=frontcover).
- Spinielli, Enrico. 2014. “Understanding Great Circle Arcs Intersection Algorithm.” October 19, 2014. https://enrico.spinielli.net/posts/2014-10-19-understanding-great-circle-arcs.
- M.A, Jayaram & Fleyeh, Hasan. (2016). Convex Hulls in Image Processing: A Scoping Review. American Journal of Intelligent Systems. 2016. 48-58. 10.5923/j.ajis.20160602.03. [pdf](https://www.researchgate.net/profile/Jayaram-Ma-2/publication/303522254).
- Klain, D. A. (2019). A probabilistic proof of the spherical excess formula (No. arXiv:1909.04505). arXiv. https://doi.org/10.48550/arXiv.1909.04505
- [`spherical_geometry`](https://github.com/spacetelescope/spherical_geometry)
- [`s2geometry`](https://github.com/google/s2geometry)

### Contributing

`sphersgeo` is an open source package written in Python.
The source code is [available on GitHub](https://github.com/spacetelescope/sphersgeo).
New contributions and contributors are very welcome!

We strive to provide a welcoming community by abiding with our [code of conduct](../CODE_OF_CONDUCT.md).
